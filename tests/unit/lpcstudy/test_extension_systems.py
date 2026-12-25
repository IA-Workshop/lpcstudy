"""Test the extension systems S1 to S6 and the pins of the frozen systems.

The frozen systems are Lorenz-63, Rossler and Chua, as fixed at the git tag
``freeze-1``. The *extension systems* are six more attractors for an
exploratory program: S1 (``rossler_hyper``, the hyperchaotic Rossler), S2
(``lorenz63_r166``), S3 (``rossler_z``, Rossler with the state ordered
(z, x, y)), S4 (``hindmarsh_rose``), S5 (``hyper_jha``) and S6
(``lorenz96_4``, Lorenz-96 at N = 4). They are outside
``verdicts.V3_SYSTEMS`` and every preset. See DEC-0037 (owner authorizes
the extension program) in docs/agent/records/decisions.md. The values come
from the specification notes docs/archive/notes/2026-10-20-math-extension-
specs.md (S1 to S3, "the specification note") and
2026-10-20-math-extension-specs-2.md (S4 to S6, "specification note 2").

The checks, with the independent reference of each:

* Pins: the three frozen specs, the presets and ``V3_SYSTEMS`` equal
  literals typed here from ``git show freeze-1:lpcstudy/systems.py``,
  ``config.py`` and ``statistics.py``. Exact equality.
* Field: each new field against a NumPy evaluation of the equations quoted
  in the researcher notes, at five fixed dyadic states.
* Jacobian: ``jax.jacfwd`` of each field against the analytic Jacobian
  written by hand in this file.
* RK4 order: Richardson self-convergence of ``make_flow_step``.
* Step halving: the check V6 of docs/study/proposal_and_methods_v3.md (v3),
  section 6, at the chosen ``max_dt``.
* Guard: ``guard_orbit`` at the bound, just above it and at NaN.
* The S2 bound 185 against the analytic trapping ball.

The slow-tier checks (cached exponents, independent Benettin) are in
``tests/slow/test_extension_lyapunov.py``.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpcstudy.systems import catalog
from lpcstudy.systems import equations as systems_fields
from lpc.systems import lyapunov
from lpc.systems import orbits
from lpcstudy.systems.catalog import SYSTEMS
from lpc.systems.orbits import OrbitDivergence, checked_bound, guard_orbit, make_flow_step
from lpcstudy.config import FULL, PILOT, SMOKE
from lpcstudy.statistics.verdicts import V3_SYSTEMS

EPS = 2.0**-52
"""Machine epsilon of float64 (round-off unit of the bounds below)."""

FROZEN = ("lorenz63", "rossler", "chua")
EXTENSION = (
    "rossler_hyper",
    "lorenz63_r166",
    "rossler_z",
    "hindmarsh_rose",
    "hyper_jha",
    "lorenz96_4",
    # Added for methods version 4 (2026-12-24), not in the notes above. The
    # equations and parameters come from arXiv:2507.04921, equation 4
    # (Lorenz-84), and arXiv:1810.06137 (Thomas, b = 0.18).
    "lorenz84",
    "thomas",
)

# Cached largest Lyapunov exponents, specification note section 0 (1 / time
# unit of the system). They only set the observation interval 1 / (30
# lambda) of the checks below.
LAMBDA = {
    "rossler_hyper": 0.11220508610149857,
    "lorenz63_r166": 0.6217010154674514,
    "rossler_z": 0.07133265490530956,
    "hindmarsh_rose": 0.21688316515721046,
    "hyper_jha": 0.3603046265219353,
    "lorenz96_4": 1.2018430962199733,
    # From ``lyapunov_record``. An independent Benettin run of 2e6 RK4 steps
    # gave 0.1654 +- 0.0033 (Lorenz-84), and 0.0338 +- 0.0008 and 0.0359 +-
    # 0.0009 from two starts (Thomas).
    "lorenz84": 0.16716867537070465,
    "thomas": 0.03442754688990761,
}
# Standard deviation of the observed coordinate (units of the coordinate),
# specification note section 1 (S1 21.58, S2 20.34, S3 2.850). A relative
# error of 10% changes nothing: the V6 margin is at least 12 (note section 2).
SIGMA_X = {
    "rossler_hyper": 21.58,
    "lorenz63_r166": 20.34,
    "rossler_z": 2.850,
    "hindmarsh_rose": 0.3057,
    "hyper_jha": 9.656,
    "lorenz96_4": 6.961,
    "lorenz84": 0.5873,
    "thomas": 2.269,
}
# (S4 0.3057, S5 9.656, S6 6.961, specification note 2 section 1; the V6 margins
# are 48, 26 and 180, so a 10% error changes nothing.)


# Pins of the frozen systems.


def test_frozen_specs_equal_the_freeze_1_literals() -> None:
    """Make sure that the three frozen specs did not change, field by field.

    Reference: the literals below, copied from ``git show freeze-1:
    lpc/systems/`` (the registry that the owner ratified). Two literals
    are added: ``lyapunov_steps = 100_000``, the value that
    ``lyapunov_cache.lyapunov_record`` used before the field existed, and
    ``estimator_starts = ("network",)``, the single network start of the
    frozen estimator.

    Tolerance: none. Floats, tuples and dicts are compared exactly, and the
    field functions by identity.
    """
    expected = {
        "lorenz63": dict(
            params={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
            dim=3,
            observed_index=0,
            initial_state=(1.0, 1.0, 1.0),
            max_dt=0.01,
            orbit_bound=40.0,
            lyapunov_steps=100_000,
            estimator_starts=("network",),
            field_fn=systems_fields.lorenz63_field,
        ),
        "rossler": dict(
            params={"a": 0.2, "b": 0.2, "c": 5.7},
            dim=3,
            observed_index=0,
            initial_state=(1.0, 1.0, 0.0),
            max_dt=0.04,
            orbit_bound=25.0,
            lyapunov_steps=100_000,
            estimator_starts=("network",),
            field_fn=systems_fields.rossler_field,
        ),
        "chua": dict(
            params={"alpha": 15.6, "beta": 28.0, "m0": -1.143, "m1": -0.714},
            dim=3,
            observed_index=0,
            initial_state=(0.7, 0.0, 0.0),
            max_dt=0.005,
            orbit_bound=3.0,
            lyapunov_steps=100_000,
            estimator_starts=("network",),
            field_fn=systems_fields.chua_field,
        ),
    }
    for name, fields in expected.items():
        spec = SYSTEMS[name]
        assert spec.name == name
        for key, value in fields.items():
            if key == "field_fn":
                assert spec.field_fn is value, (name, key)
            else:
                assert getattr(spec, key) == value, (name, key)
                assert type(getattr(spec, key)) is type(value), (name, key)
    # Every field of the dataclass is pinned: a new field must be added here.
    assert {f.name for f in dataclasses.fields(catalog.SystemSpec)} == (
        set(expected["chua"]) | {"name"}
    )


def test_presets_and_v3_systems_are_unchanged() -> None:
    """Make sure that the presets and ``V3_SYSTEMS`` equal the literals.

    The presets are compared by ``core_systems``.

    Reference: ``config.py`` and ``statistics.py`` at freeze-1, typed here
    (FULL and PILOT run the three systems, SMOKE runs Lorenz-63 only).
    Tolerance: none. Tuples are compared exactly.
    """
    three = ("lorenz63", "rossler", "chua")
    assert FULL.core_systems == three
    assert PILOT.core_systems == three
    assert SMOKE.core_systems == ("lorenz63",)
    assert V3_SYSTEMS == three


def test_registry_is_frozen_three_plus_the_extension_entries() -> None:
    """Make sure that the registry holds the frozen three and the extensions.

    Reference: DEC-0037 (owner authorizes the extension program) and the
    specification note section 0, written out here. No extension system is in
    a preset or in ``V3_SYSTEMS``. Tolerance: none.
    """
    assert set(SYSTEMS) == set(FROZEN) | set(EXTENSION)
    for name in EXTENSION:
        assert name not in FULL.core_systems
        assert name not in V3_SYSTEMS


def test_extension_specs_equal_the_specification_values() -> None:
    """Make sure that the extension specs equal the specification values.

    Reference: the table of section 0 of the specification notes, typed here
    (not read from the code), field by field. ``estimator_starts`` is the
    two-start fix of the V7 diagnosis on S2, S4, S5 and S6 only, typed here.
    The fix keeps the lower final cost of the network start and a
    nearest-neighbor pair start (docs/archive/notes/2026-10-25-v7-diagnosis.md,
    section 6). V7 is the efficiency check of the estimator (v3 section 6).
    Tolerance: none. The comparison is exact.
    """
    expected = {
        "rossler_hyper": dict(
            params={"a": 0.25, "b": 3.0, "c": 0.5, "d": 0.05},
            dim=4,
            observed_index=0,
            initial_state=(-10.0, -6.0, 0.0, 10.0),
            max_dt=0.005,
            orbit_bound=460.0,
            lyapunov_steps=2_000_000,
            estimator_starts=("network",),
        ),
        "lorenz63_r166": dict(
            params={"sigma": 10.0, "rho": 166.1, "beta": 8.0 / 3.0},
            dim=3,
            observed_index=0,
            initial_state=(1.0, 1.0, 1.0),
            max_dt=0.002,
            orbit_bound=185.0,
            lyapunov_steps=4_000_000,
            estimator_starts=("network", "pair"),
        ),
        "rossler_z": dict(
            params={"a": 0.2, "b": 0.2, "c": 5.7},
            dim=3,
            observed_index=0,
            initial_state=(0.0, 1.0, 1.0),
            max_dt=0.04,
            orbit_bound=50.0,
            lyapunov_steps=1_000_000,
            estimator_starts=("network",),
        ),
        # Specification note 2, section 0 (S4 to S6).
        "hindmarsh_rose": dict(
            params={
                "a": 0.49,
                "b": 1.0,
                "c": 0.0322,
                "d": 1.0,
                "s": 1.0,
                "tx": 0.03,
                "tz": 0.8,
            },
            dim=3,
            observed_index=0,
            initial_state=(0.1, 0.1, 0.1),
            max_dt=0.0025,
            orbit_bound=5.0,
            lyapunov_steps=2_000_000,
            estimator_starts=("network", "pair"),
        ),
        "hyper_jha": dict(
            params={"a": 10.0, "b": 28.0, "c": 2.667, "d": 1.3},
            dim=4,
            observed_index=0,
            initial_state=(1.0, 1.0, 1.0, 1.0),
            max_dt=0.0025,
            orbit_bound=80.0,
            lyapunov_steps=2_000_000,
            estimator_starts=("network", "pair"),
        ),
        "lorenz96_4": dict(
            params={"F": 20.0},
            dim=4,
            observed_index=0,
            initial_state=(20.0, 20.01, 20.0, 20.0),
            max_dt=0.005,
            orbit_bound=60.0,
            lyapunov_steps=1_000_000,
            estimator_starts=("network", "pair"),
        ),
        "lorenz84": dict(
            params={"a": 0.25, "b": 4.0, "F": 8.0, "G": 1.0},
            dim=3,
            observed_index=0,
            initial_state=(1.0, 1.0, 1.0),
            max_dt=0.01,
            orbit_bound=5.0,
            lyapunov_steps=1_000_000,
            estimator_starts=("network", "pair"),
        ),
        "thomas": dict(
            params={"b": 0.18},
            dim=3,
            observed_index=0,
            initial_state=(1.0, 0.0, 0.5),
            max_dt=0.05,
            orbit_bound=6.0,
            lyapunov_steps=1_000_000,
            estimator_starts=("network", "pair"),
        ),
    }
    for name, fields in expected.items():
        spec = SYSTEMS[name]
        assert spec.name == name
        for key, value in fields.items():
            assert getattr(spec, key) == value, (name, key)
    assert set(expected) == set(EXTENSION)
    assert SYSTEMS["lorenz63_r166"].field_fn is systems_fields.lorenz63_field
    assert SYSTEMS["hindmarsh_rose"].field_fn is systems_fields.hindmarsh_rose_field
    assert SYSTEMS["hyper_jha"].field_fn is systems_fields.hyper_jha_field
    assert SYSTEMS["lorenz96_4"].field_fn is systems_fields.lorenz96_ring_field
    assert SYSTEMS["lorenz84"].field_fn is systems_fields.lorenz84_field
    assert SYSTEMS["thomas"].field_fn is systems_fields.thomas_field


# Fields and Jacobians of the extension systems.

# Five dyadic states per system (every coordinate is a multiple of 1/8, so a
# product of two coordinates is exact and the only round-off is in the sums
# and in the products with the non-dyadic parameters).
STATES = {
    "lorenz84": [
        (1.0, 1.0, 1.0),
        (2.25, -0.5, 0.125),
        (-0.5, 2.0, -1.75),
        (0.0, 0.375, 2.125),
        (1.5, -2.0, -0.625),
    ],
    "thomas": [
        (1.0, 0.0, 0.5),
        (-4.125, 3.5, 0.25),
        (2.0, -2.25, 4.0),
        (0.125, 1.5, -3.0),
        (3.75, -0.5, -1.25),
    ],
    "rossler_hyper": [
        (-10.0, -6.0, 0.0, 10.0),
        (0.5, 1.25, -2.0, 0.125),
        (-24.75, 3.5, 12.25, 25.5),
        (60.0, -0.375, 4.0, -7.5),
        (-100.0, 40.0, 0.75, 1.0),
    ],
    "lorenz63_r166": [
        (1.0, 1.0, 1.0),
        (-20.5, 7.25, 150.0),
        (35.0, -40.125, 200.5),
        (0.125, 2.0, 10.0),
        (-55.5, -3.75, 180.25),
    ],
    "rossler_z": [
        (0.0, 1.0, 1.0),
        (0.5, 2.25, -3.0),
        (12.0, -8.5, 6.5),
        (0.0625, 9.0, 4.0),
        (3.0, -5.25, -9.75),
    ],
    "hindmarsh_rose": [
        (0.1015625, 0.0625, 0.125),
        (0.5, -0.25, 0.125),
        (-0.75, 0.375, -0.125),
        (1.5, -0.125, 0.25),
        (-0.0625, 0.5, -0.375),
    ],
    "hyper_jha": [
        (1.0, 1.0, 1.0, 1.0),
        (-12.5, 7.25, 30.0, -60.5),
        (20.0, -15.125, 22.5, 150.0),
        (0.125, 2.0, 10.0, -0.5),
        (-30.5, -3.75, 40.25, 300.0),
    ],
    "lorenz96_4": [
        (20.0, 20.01, 20.0, 20.0),
        (2.5, -3.25, 8.0, 1.5),
        (-10.5, 4.75, 12.0, -6.25),
        (18.0, 0.5, -7.5, 9.0),
        (0.125, 6.0, -14.5, 3.0),
    ],
}

# Round-off bound factor K of the field and Jacobian checks (dimensionless):
# ``|diff| <= K eps sum|terms|``. Each
# evaluation (code and reference) of a component with ``q`` floating-point
# operations on the path of its worst term and ``n`` terms has a relative error
# of at most ``(q + n - 1) eps / 2`` of ``sum|terms|``, and the difference of
# two such evaluations at most ``(q + n - 1) eps``. For the sums of at most
# three terms of two operations (S1 to S3, S5, S6) this is at most 4; for S4
# (``a x^3 / tx`` is four operations, five terms) it is 8.
TOLERANCE_FACTOR = {name: 4.0 for name in EXTENSION}
TOLERANCE_FACTOR["hindmarsh_rose"] = 8.0
# Lorenz-84 sums four terms of up to two operations. Thomas has a sine, and the
# sines of XLA and NumPy can each be wrong by a few units in the last place.
TOLERANCE_FACTOR["lorenz84"] = TOLERANCE_FACTOR["thomas"] = 8.0


def reference_field(name: str, state: np.ndarray, p: dict) -> tuple:
    """Return the NumPy field and the absolute sum of the terms per component.

    The equations are those quoted in the researcher notes. S1 (Rossler 1979,
    researcher note 2026-10-19 request 1; Dysts ``HyperRossler``):
    ``x' = -y - z, y' = x + a y + w, z' = b + x z, w' = -c z + d w``.
    S2 (Lorenz 1963): ``x' = sigma (y - x), y' = x (rho - z) - y,
    z' = x y - beta z``. S3 (Rossler 1976 with the state ordered (z, x, y)):
    ``z' = b + z (x - c), x' = -y - z, y' = x + a y``. S4 to S6: the relayed
    Dysts ``_rhs`` lines, typed in the branches below.
    """
    s = [float(v) for v in state]
    if name == "rossler_hyper":
        x, y, z, w = s
        terms = [
            [-y, -z],
            [x, p["a"] * y, w],
            [p["b"], x * z],
            [-p["c"] * z, p["d"] * w],
        ]
    elif name == "lorenz63_r166":
        x, y, z = s
        terms = [
            [p["sigma"] * y, -p["sigma"] * x],
            [x * p["rho"], -x * z, -y],
            [x * y, -p["beta"] * z],
        ]
    elif name == "rossler_z":
        z, x, y = s
        terms = [
            [p["b"], z * x, -z * p["c"]],
            [-y, -z],
            [x, p["a"] * y],
        ]
    elif name == "hindmarsh_rose":
        # Typed from the relay of Dysts ``HindmarshRose._rhs`` (researcher note
        # 2026-10-20, equations relay), lines 4 to 6 of the quoted class.
        x, y, z = s
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        sp, tx, tz = p["s"], p["tx"], p["tz"]
        terms = [
            [-x, 1 / tx * y, -a / tx * x**3, b / tx * x**2, 1 / tx * z],
            [-a * x**3, -(d - b) * x**2, z],
            [-sp / tz * x, -1 / tz * z, c / tz],
        ]
    elif name == "hyper_jha":
        # Relay of Dysts ``HyperJha._rhs`` (same note), lines 4 to 7.
        x, y, z, w = s
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        terms = [
            [a * y, -a * x, w],
            [-x * z, b * x, -y],
            [x * y, -c * z],
            [-x * z, d * w],
        ]
    elif name == "lorenz84":
        x, y, z = s
        a, b = p["a"], p["b"]
        terms = [
            [-(y**2), -(z**2), -a * x, a * p["F"]],
            [x * y, -b * x * z, -y, p["G"]],
            [b * x * y, x * z, -z],
        ]
    elif name == "thomas":
        x, y, z = s
        b = p["b"]
        terms = [
            [np.sin(y), -b * x],
            [np.sin(z), -b * y],
            [np.sin(x), -b * z],
        ]
    else:
        # Relay of Dysts ``Lorenz96.rhs`` (same note), lines 4 to 7, written out
        # for N = 4 (``X[-2] = X2``, ``X[-1] = X3``, ``X[-3] = X1``, and the
        # slice ``Xdot[2:-1]`` is the single entry ``Xdot[2]``).
        x0, x1, x2, x3 = s
        f = p["F"]
        terms = [
            [(x1 - x2) * x3, -x0, f],
            [(x2 - x3) * x0, -x1, f],
            [(x3 - x0) * x1, -x2, f],
            [(x0 - x1) * x2, -x3, f],
        ]
    value = np.array([sum(t) for t in terms])
    scale = np.array([sum(abs(v) for v in t) for t in terms])
    return value, scale


def test_extension_fields_match_the_quoted_equations() -> None:
    """Make sure that each field equals a NumPy evaluation of the equations.

    Reference: ``reference_field`` (equations in its docstring), evaluated in
    float64 NumPy at five dyadic states per system, independent of the code.

    Tolerance: ``|diff| <= K eps sum|terms|`` per component with ``K`` from
    ``TOLERANCE_FACTOR`` (derivation there: 4 for sums of at most three terms,
    8 for S4). For S4 to S6 the reference is the relayed Dysts code (the
    transcribed ``_rhs`` lines, which specification note 2 section 12 requires
    to be matched term by term), so this test is that match.
    """
    for name in EXTENSION:
        spec = SYSTEMS[name]
        for state in STATES[name]:
            got = np.asarray(
                spec.field_fn(jnp.asarray(state), spec.params), dtype=float
            )
            want, scale = reference_field(name, np.asarray(state), spec.params)
            assert got.shape == (spec.dim,)
            factor = TOLERANCE_FACTOR[name]
            assert np.all(np.abs(got - want) <= factor * EPS * scale), (
                name,
                state,
                got - want,
            )


def analytic_jacobian(name: str, state: tuple, p: dict) -> tuple:
    """Return the hand-derived Jacobian and its entrywise sum of |terms|."""
    if name == "rossler_hyper":
        x, y, z, w = state
        a, c, d = p["a"], p["c"], p["d"]
        jac = [
            [0.0, -1.0, -1.0, 0.0],
            [1.0, a, 0.0, 1.0],
            [z, 0.0, x, 0.0],
            [0.0, 0.0, -c, d],
        ]
        scale = [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, abs(a), 0.0, 1.0],
            [abs(z), 0.0, abs(x), 0.0],
            [0.0, 0.0, abs(c), abs(d)],
        ]
    elif name == "lorenz63_r166":
        x, y, z = state
        sg, rho, bt = p["sigma"], p["rho"], p["beta"]
        jac = [[-sg, sg, 0.0], [rho - z, -1.0, -x], [y, x, -bt]]
        scale = [
            [abs(sg), abs(sg), 0.0],
            [abs(rho) + abs(z), 1.0, abs(x)],
            [abs(y), abs(x), abs(bt)],
        ]
    elif name == "rossler_z":
        z, x, y = state
        a, c = p["a"], p["c"]
        jac = [[x - c, z, 0.0], [-1.0, 0.0, -1.0], [0.0, 1.0, a]]
        scale = [
            [abs(x) + abs(c), abs(z), 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, abs(a)],
        ]
    elif name == "hindmarsh_rose":
        x, y, z = state
        a, b, d = p["a"], p["b"], p["d"]
        sp, tx, tz = p["s"], p["tx"], p["tz"]
        jac = [
            [-1.0 + (-3 * a * x**2 + 2 * b * x) / tx, 1 / tx, 1 / tx],
            [-3 * a * x**2 - 2 * (d - b) * x, 0.0, 1.0],
            [-sp / tz, 0.0, -1 / tz],
        ]
        scale = [
            [
                1.0 + (3 * a * x**2 + 2 * abs(b * x)) / tx,
                1 / tx,
                1 / tx,
            ],
            [3 * a * x**2 + 2 * abs((d - b) * x), 0.0, 1.0],
            [abs(sp) / tz, 0.0, 1 / tz],
        ]
    elif name == "hyper_jha":
        x, y, z, w = state
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        jac = [
            [-a, a, 0.0, 1.0],
            [-z + b, -1.0, -x, 0.0],
            [y, x, -c, 0.0],
            [-z, 0.0, -x, d],
        ]
        scale = [
            [abs(a), abs(a), 0.0, 1.0],
            [abs(z) + abs(b), 1.0, abs(x), 0.0],
            [abs(y), abs(x), abs(c), 0.0],
            [abs(z), 0.0, abs(x), abs(d)],
        ]
    elif name == "lorenz84":
        x, y, z = state
        a, b = p["a"], p["b"]
        jac = [
            [-a, -2 * y, -2 * z],
            [y - b * z, x - 1.0, -b * x],
            [b * y + z, b * x, x - 1.0],
        ]
        scale = [
            [a, 2 * abs(y), 2 * abs(z)],
            [abs(y) + b * abs(z), abs(x) + 1.0, b * abs(x)],
            [b * abs(y) + abs(z), b * abs(x), abs(x) + 1.0],
        ]
    elif name == "thomas":
        x, y, z = state
        b = p["b"]
        jac = [
            [-b, np.cos(y), 0.0],
            [0.0, -b, np.cos(z)],
            [np.cos(x), 0.0, -b],
        ]
        scale = np.abs(jac)
    else:
        # X_k' = (X_{k+1} - X_{k-2}) X_{k-1} - X_k + F, indices mod 4:
        # d/dX_{k+1} = X_{k-1}; d/dX_{k-2} = -X_{k-1}; d/dX_{k-1} =
        # X_{k+1} - X_{k-2}; d/dX_k = -1.
        n = 4
        jac = np.zeros((n, n))
        scale = np.zeros((n, n))
        for k in range(n):
            up, down, prev = (k + 1) % n, (k - 2) % n, (k - 1) % n
            jac[k, up] += state[prev]
            jac[k, down] -= state[prev]
            jac[k, prev] += state[up] - state[down]
            jac[k, k] -= 1.0
            scale[k, up] += abs(state[prev])
            scale[k, down] += abs(state[prev])
            scale[k, prev] += abs(state[up]) + abs(state[down])
            scale[k, k] += 1.0
    return np.array(jac), np.array(scale)


def test_extension_jacobians_match_the_analytic_ones() -> None:
    """Make sure that ``jax.jacfwd`` of each field equals the hand Jacobian.

    Reference: the partial derivatives of the equations of ``reference_field``,
    differentiated by hand in ``analytic_jacobian``, at the same states.

    Tolerance: ``|diff| <= K eps sum|terms|`` per entry, ``K`` from
    ``TOLERANCE_FACTOR``. Each entry is a sum of at most a few products, and
    automatic differentiation adds no truncation error.
    """
    for name in EXTENSION:
        spec = SYSTEMS[name]
        jac_fn = jax.jacfwd(lambda s, spec=spec: spec.field_fn(s, spec.params))
        for state in STATES[name]:
            got = np.asarray(jac_fn(jnp.asarray(state)), dtype=float)
            want, scale = analytic_jacobian(name, state, spec.params)
            assert got.shape == (spec.dim, spec.dim)
            factor = TOLERANCE_FACTOR[name]
            assert np.all(np.abs(got - want) <= factor * EPS * scale), (
                name,
                state,
            )


def test_s3_is_the_registry_rossler_with_permuted_coordinates() -> None:
    """S3's field is the registry Rossler field in the order (z, x, y).

    Reference: ``fields.rossler_field`` (the frozen field, an independent
    function from the new one). Tolerance: ``4 eps sum|terms|`` per component
    (``reference_field`` scale), since both evaluate the same expressions in
    float64 and the permutation only reorders them.
    """
    spec = SYSTEMS["rossler_z"]
    for z, x, y in STATES["rossler_z"]:
        got = np.asarray(
            spec.field_fn(jnp.asarray((z, x, y)), spec.params), dtype=float
        )
        classic = np.asarray(
            systems_fields.rossler_field(jnp.asarray((x, y, z)), spec.params),
            dtype=float,
        )  # (x', y', z')
        _, scale = reference_field("rossler_z", np.asarray((z, x, y)), spec.params)
        want = np.array([classic[2], classic[0], classic[1]])
        assert np.all(np.abs(got - want) <= 4 * EPS * scale)


def test_divergence_identities_pin_the_transcribed_equations() -> None:
    """The trace of the Jacobian equals the closed-form divergence (S4 to S6).

    Reference (specification note 2, sections 6 and 12): S5
    ``-a - 1 - c + d`` (a constant, = -12.367), S6 ``-N`` = -4 exactly (the
    quadratic term never contains ``X_k`` itself), S4
    ``-1 + (2 b x - 3 a x^2) / tx - 1 / tz`` (state dependent). The sums are
    typed here from the equations, not read from the code; the trace is taken
    from ``jax.jacfwd`` of the code's field at the five dyadic states.

    Tolerance: ``K eps sum|terms|`` with ``K`` from ``TOLERANCE_FACTOR`` times
    the number of diagonal terms (a sum of ``m`` diagonal entries adds ``m - 1``
    roundings of the same size): 4 * 4 eps for S5 and S6, 8 * 3 eps for S4.
    """
    for name in ("hindmarsh_rose", "hyper_jha", "lorenz96_4"):
        spec = SYSTEMS[name]
        p = spec.params
        jac_fn = jax.jacfwd(lambda s, spec=spec: spec.field_fn(s, spec.params))
        for state in STATES[name]:
            trace = float(np.trace(np.asarray(jac_fn(jnp.asarray(state)))))
            if name == "hyper_jha":
                want = -p["a"] - 1.0 - p["c"] + p["d"]
                scale = p["a"] + 1.0 + p["c"] + p["d"]
            elif name == "lorenz96_4":
                want, scale = -4.0, 4.0
            else:
                x = state[0]
                want = (
                    -1.0
                    + (2 * p["b"] * x - 3 * p["a"] * x**2) / p["tx"]
                    - 1.0 / p["tz"]
                )
                scale = (
                    1.0
                    + (2 * abs(p["b"] * x) + 3 * p["a"] * x**2) / p["tx"]
                    + 1.0 / p["tz"]
                )
            bound = TOLERANCE_FACTOR[name] * spec.dim * EPS * scale
            assert abs(trace - want) <= bound, (name, state, trace, want)


# Observed order of the RK4 integrator.


def _attractor_states(name: str, count: int) -> list[np.ndarray]:
    """Return ``count`` states of the orbit, 150 steps apart, after burn-in."""
    spec = SYSTEMS[name]
    interval = 1.0 / (30.0 * LAMBDA[name])
    flow = make_flow_step(spec, spec.params, interval)
    orbit = orbits.simulate_trajectory(
        flow, jnp.asarray(spec.initial_state), 3000 + 150 * count
    )
    return [orbit[3000 + 150 * k] for k in range(count)]


# Substeps of the coarsest run over a horizon of half a Lyapunov time. A
# scan fixed the counts before the test was written (T = 0.5 / 1 Lyapunov
# times, n = 20 ... 320, and up to 1280 for S2). Each is the smallest count
# in the scan table for which the coarsest self-difference is below 1e-3 and
# the three observed orders are in the asymptotic range. The acceptance
# interval [3.8, 4.2] did not change.
# S1 has a new specification (new lambda, so new attractor states), and a
# second scan fixed its count again (n = 160 gave orders 4.08, 4.43, 3.75.
# 320 gave 4.04, 4.30, 3.88. 640 gives 4.02, 4.18, 3.94. 1280 gives 4.01,
# 4.10, 3.97). 640 is the smallest count with all three in the interval.
COARSE_SUBSTEPS = {
    "rossler_hyper": 640,
    "lorenz63_r166": 640,
    "rossler_z": 160,
    # S4 to S6: the smallest count of the scan (n = 80 ... 1280, T = 0.5 LT)
    # with all three observed orders in [3.8, 4.2], fixed before the test was
    # written. S4: n = 80 gave 4.60, 3.88, 3.92, and n = 160 gives 3.97,
    # 3.94, 3.96. S5: 160 gave 4.09, 3.78, 3.73, and 320 gives 4.05, 3.90,
    # 3.89. S6: 80 gives 3.96, 3.98, 4.04. The premise window is met: e2
    # above 1e-11 and e1 below 1e-3.
    "hindmarsh_rose": 160,
    "hyper_jha": 320,
    "lorenz96_4": 80,
    # The same scan (n = 10 ... 2560). Lorenz-84: 320 gave 3.78, and 640
    # gives 3.90 to 4.03. Thomas: 80 is the first count with e1 below 1e-3.
    "lorenz84": 640,
    "thomas": 80,
}


@pytest.mark.parametrize("name", EXTENSION)
def test_rk4_observed_order_is_four(name: str) -> None:
    """Make sure that RK4 on the new field has observed order 4 (Richardson).

    Reference: self-convergence. With the same horizon ``T = 0.5 / lambda``
    and ``n``, ``2n``, ``4n`` substeps, ``e1 = |x_n - x_2n|`` and ``e2 =
    |x_2n - x_4n|`` (max norm over the state), and the observed order
    ``log2(e1 / e2)`` (``e1 / e2 = 2^p`` for a leading error ``C h^p``). No
    closed-form solution exists, so no other reference is available. The
    integrator tests of the frozen systems use the same method.

    Tolerance: the observed order in [3.8, 4.2] of the plan, at every one of 3
    attractor states. Premise asserted: ``e2 > 1e-11`` (above round-off, about
    1e-13 for O(10) states over a few hundred steps) and ``e1 < 1e-3`` (so the
    leading term dominates).
    """
    spec = SYSTEMS[name]
    horizon = 0.5 / LAMBDA[name]
    states = jnp.asarray(np.stack(_attractor_states(name, 3)))

    def final(n: int) -> np.ndarray:
        """Return the states after one horizon with ``n`` substeps."""
        # max_dt slightly above horizon / n so that ceil(horizon / max_dt) = n.
        tiny = dataclasses.replace(spec, max_dt=horizon / n * (1.0 + 1e-9))
        step = make_flow_step(tiny, spec.params, horizon)
        return np.asarray(jax.jit(jax.vmap(step))(states))

    n = COARSE_SUBSTEPS[name]
    coarse, middle, fine = final(n), final(2 * n), final(4 * n)
    e1 = np.max(np.abs(coarse - middle), axis=1)
    e2 = np.max(np.abs(middle - fine), axis=1)
    assert np.all(e2 > 1e-11), e2
    assert np.all(e1 < 1e-3), e1
    order = np.log2(e1 / e2)
    assert np.all((order >= 3.8) & (order <= 4.2)), order


# Step halving (check V6).


@pytest.mark.parametrize("name", EXTENSION)
def test_integrator_step_halving_meets_v6(name: str) -> None:
    """Make sure that a halved ``max_dt`` moves x by under 1e-3 sigma_x in 1 LT.

    LT is a Lyapunov time.

    Reference: the criterion V6 of v3 section 6, not a computed value. Over 20
    attractor states and 30 observation steps (1 LT, with the interval ``1 /
    (30 lambda)``), ``max |x_h - x_{h/2}| / sigma_x < 1e-3`` for the
    ``max_dt`` h of the spec. The two flows are built with ``make_flow_step``
    (the substep rule of the code) and iterated with a scan written in this
    test.

    Tolerance: the criterion 1e-3 itself, unchanged. The specification note
    measured 1.1e-6 (S1), 1.7e-5 (S2) and 1.2e-4 (S3) on its own states.
    """
    spec = SYSTEMS[name]
    interval = 1.0 / (30.0 * LAMBDA[name])
    starts = jnp.asarray(np.stack(_attractor_states(name, 20)))
    coarse = make_flow_step(spec, spec.params, interval)
    fine = make_flow_step(
        dataclasses.replace(spec, max_dt=spec.max_dt / 2), spec.params, interval
    )

    def path(step, state):
        """Return the observed coordinate over 30 steps from ``state``."""
        def body(s, _):
            """Take one step and return the new state and its observation."""
            nxt = step(s)
            return nxt, nxt[spec.observed_index]

        return jax.lax.scan(body, state, None, length=30)[1]

    a = np.asarray(jax.jit(jax.vmap(lambda s: path(coarse, s)))(starts))
    b = np.asarray(jax.jit(jax.vmap(lambda s: path(fine, s)))(starts))
    statistic = np.max(np.abs(a - b)) / SIGMA_X[name]
    assert np.isfinite(statistic)
    assert statistic < 1e-3, statistic


# The orbit guard.


@pytest.mark.parametrize("name", EXTENSION)
def test_guard_accepts_the_bound_and_refuses_above_it_and_nan(name: str) -> None:
    """Make sure that ``guard_orbit`` accepts |x| = B and refuses more or NaN.

    It refuses B(1 + 1e-9) and NaN.

    Reference: the definition of the guard (closed bound, finite values),
    written out here with hand-built arrays. ``|x| = B`` is exactly
    representable, and ``B (1 + 1e-9)`` exceeds it by 1e-9 relative, 4e6 eps.
    Also checked: the positive and the negative side, a real orbit of 20 000
    steps is accepted with its maximum below B (an exact comparison), and
    ``checked_bound`` returns the bound of the spec.
    """
    spec = SYSTEMS[name]
    bound = spec.orbit_bound
    assert checked_bound(spec) == bound
    base = np.zeros((5, spec.dim))
    for sign in (1.0, -1.0):
        at = base.copy()
        at[3, 0] = sign * bound
        assert guard_orbit(spec, "main", at) == bound
        above = base.copy()
        above[3, 0] = sign * bound * (1.0 + 1e-9)
        with pytest.raises(OrbitDivergence, match="step 3"):
            guard_orbit(spec, "main", above)
    for bad in (np.nan, np.inf):
        nonfinite = base.copy()
        nonfinite[2, spec.dim - 1] = bad  # a coordinate other than x
        with pytest.raises(OrbitDivergence, match="non-finite"):
            guard_orbit(spec, "main", nonfinite)
    interval = 1.0 / (30.0 * LAMBDA[name])
    orbit = orbits.simulate_trajectory(
        make_flow_step(spec, spec.params, interval),
        jnp.asarray(spec.initial_state),
        20_000,
    )
    assert guard_orbit(spec, "statistics", orbit) < bound


def test_s3_keeps_the_observed_index_refusal() -> None:
    """Make sure that S3 observes index 0 and that index 2 is refused.

    S3 is a spec with a permuted state.

    Reference: the ratified guard, with the bound on coordinate 0 only. S3
    observes the Rossler z as its coordinate 0, so no exception is needed, and
    a spec with ``observed_index = 2`` is still refused.
    """
    spec = SYSTEMS["rossler_z"]
    assert spec.observed_index == 0
    with pytest.raises(ValueError, match="observed_index"):
        checked_bound(dataclasses.replace(spec, observed_index=2))


# The S2 bound (analytic).


def trapping_radius(sigma: float, rho: float, beta: float) -> float:
    """Return ``sqrt(max_E V)``, the largest |x| inside the trapping ball.

    With ``V = x^2 + y^2 + (z - sigma - rho)^2`` and ``c = sigma + rho``,
    ``dV/dt = -2 sigma x^2 - 2 y^2 - 2 beta (z - c/2)^2 + beta c^2 / 2``
    (checked numerically below), negative outside the ellipsoid E:
    ``sigma x^2 + y^2 + beta u^2 <= beta c^2 / 4`` with ``u = z - c/2``. The
    ball ``V <= max_E V`` is forward invariant, and ``x^2 <= V``. On E, for
    ``sigma > 1`` the maximum of ``V`` at a given ``u`` has ``x = 0`` and
    ``y^2 = beta (c^2/4 - u^2)``, so
    ``V(u) = beta (c^2/4 - u^2) + (u - c/2)^2``, a concave parabola
    (``beta > 1``) with its maximum at
    ``u = -c / (2 (beta - 1))``.
    """
    assert sigma > 1.0 and beta > 1.0
    c = sigma + rho
    u = -c / (2.0 * (beta - 1.0))
    assert abs(u) <= c / 2.0
    value = beta * (c * c / 4.0 - u * u) + (u - c / 2.0) ** 2
    return math.sqrt(value)


def test_lorenz_trapping_identity_and_the_s2_bound() -> None:
    """The S2 bound 185 is the trapping radius 181.88 rounded up.

    Reference: the identity ``dV/dt`` of ``trapping_radius`` is checked by a
    NumPy evaluation of the Lorenz field (not the code under test) at random
    states, to 1e-12 relative (round-off of a few terms of size 1e5). The
    radius is compared with the specification note's 181.88 (SLSQP and surface
    sampling, two decimals: tolerance 5e-3) and, for the registry, with the
    ratified 40 (radius 39.25 < 40 <= 40).

    Tolerance: the two-decimal rounding of the note; the closed form is exact
    up to round-off.
    """
    sigma, beta = 10.0, 8.0 / 3.0
    rng = np.random.default_rng(20261020)
    for rho in (28.0, 166.1):
        c = sigma + rho
        for _ in range(50):
            x, y, z = rng.normal(scale=100.0, size=3)
            dx, dy, dz = sigma * (y - x), x * (rho - z) - y, x * y - beta * z
            dv = 2 * (x * dx + y * dy + (z - c) * dz)
            closed = (
                -2 * sigma * x * x
                - 2 * y * y
                - 2 * beta * (z - c / 2) ** 2
                + beta * c * c / 2
            )
            assert abs(dv - closed) <= 1e-12 * (abs(dv) + abs(closed) + 1.0)
    assert abs(trapping_radius(sigma, 166.1, beta) - 181.88) < 5e-3
    assert abs(trapping_radius(sigma, 28.0, beta) - 39.25) < 5e-3
    assert 181.88 < SYSTEMS["lorenz63_r166"].orbit_bound == 185.0
    assert trapping_radius(sigma, 28.0, beta) < SYSTEMS["lorenz63"].orbit_bound


# Lyapunov reference rows.


def test_lyapunov_references_cover_every_registry_system() -> None:
    """Make sure that every registry system has a Lyapunov reference row.

    S1 has the published one.

    Reference: the specification note, sections 1.1 and 7, typed here: S1
    0.1121 (Ramasubramanian and Sriram 1999, Table 1, standard method),
    tolerance 3%. S2 and S3 have no confirmed published value (empty list). The
    table builder compares the cached S1 value 0.11220509 with 0.1121: the
    relative difference ``0.11220509 / 0.1121 - 1 = 0.000937`` is computed here
    by hand and must print as ``+0.09%`` and PASS (3% > 0.09%).

    Tolerance: none for the keys and constants. The printed text is exact.
    """
    from lpcstudy.report import check_tables

    assert set(check_tables.LYAPUNOV_REFERENCES) == set(SYSTEMS)
    rows = check_tables.LYAPUNOV_REFERENCES["rossler_hyper"]
    assert len(rows) == 1
    assert rows[0][:2] == (0.1121, 0.03)
    assert "Ramasubramanian" in rows[0][2]
    assert check_tables.LYAPUNOV_REFERENCES["lorenz63_r166"] == []
    assert check_tables.LYAPUNOV_REFERENCES["rossler_z"] == []
    results = {
        "systems": {
            "rossler_hyper": {"context": {"lambda_max": LAMBDA["rossler_hyper"]}},
            "lorenz63_r166": {"context": {"lambda_max": LAMBDA["lorenz63_r166"]}},
        }
    }
    lines = check_tables.lyapunov_lines(results, ["rossler_hyper", "lorenz63_r166"])
    hyper = [ln for ln in lines if ln.startswith("| rossler_hyper")]
    assert len(hyper) == 1 and "+0.09%" in hyper[0] and "PASS" in hyper[0]
    other = [ln for ln in lines if ln.startswith("| lorenz63_r166")]
    assert len(other) == 1
    assert "no confirmed published value" in other[0]


def test_lyapunov_rows_of_s4_to_s6_have_no_published_value() -> None:
    """Make sure that S4 to S6 have empty reference lists and the no-value row.

    Reference: specification note 2, section 6 (no published lambda for any of
    the three, and the Dysts Lyapunov fields are not references). S6 is
    Lorenz-96 at N = 4, F = 20, and published Lorenz-96 spectra for other N and
    F are not this system. Exact substring checks.
    """
    from lpcstudy.report import check_tables

    names = ("hindmarsh_rose", "hyper_jha", "lorenz96_4")
    for name in names:
        assert check_tables.LYAPUNOV_REFERENCES[name] == []
    results = {
        "systems": {n: {"context": {"lambda_max": LAMBDA[n]}} for n in names}
    }
    lines = check_tables.lyapunov_lines(results, list(names))
    for name in names:
        row = [ln for ln in lines if ln.startswith(f"| {name} ")]
        assert len(row) == 1
        assert "no confirmed published value" in row[0]
        assert "DEC-0010" not in row[0]
        assert ("published Lorenz-96 spectra" in row[0]) == (
            name == "lorenz96_4"
        )


def _linear_spec(rates: tuple[float, ...]) -> catalog.SystemSpec:
    """Return a spec of ``x' = diag(rates) x`` with a loose orbit bound."""
    rate_vec = jnp.asarray(rates, dtype=jnp.float64)
    return catalog.SystemSpec(
        name="linear",
        field_fn=lambda state, params: rate_vec * state,
        params={},
        dim=len(rates),
        observed_index=0,
        initial_state=(1.0,) * len(rates),
        max_dt=0.05,
        orbit_bound=1e6,
    )


def test_spectrum_of_a_linear_system_is_its_rates() -> None:
    """Make sure that the spectrum of ``x' = diag(r) x`` is ``r``.

    The spectrum is sorted, largest first.

    Reference: the exact solution (the exponents are the rates). Tolerance
    1e-7: RK4 over one substep of 0.05 has relative growth error ``(r dt)^5 /
    120`` (about 8e-11 for r = 0.5), divided by dt, so 2e-9. The QR round-off
    is near 1e-13. So 1e-7 is 50 times the discretization error.
    """
    rates = (0.1, -0.2, -0.5)
    got = lyapunov.lyapunov_spectrum(_linear_spec(rates), 0.5, 200, 10)
    assert got.shape == (3,)
    np.testing.assert_allclose(got, rates, atol=1e-7, rtol=0.0)


def test_spectrum_of_lorenz63_sums_to_minus_trace() -> None:
    """Make sure that the Lorenz-63 exponents sum to ``-(sigma + 1 + beta)``.

    The sum follows from the Liouville theorem.

    Reference: the constant divergence of the field, ``-(10 + 1 + 8/3)``,
    computed here by hand. Tolerance 1e-3: the sum is a property of the flow.
    The determinant of the RK4 map differs from it by ``O(dt^4)`` with dt =
    0.005 (about 1e-9 per unit time times a constant under 10 ^ 4). The finite
    average adds only round-off, because the sum of log-growths is exact per
    step. The bound is 1e-3, fixed before the run.
    """
    spec = catalog.SYSTEMS["lorenz63"]
    got = lyapunov.lyapunov_spectrum(spec, 20 * spec.max_dt, 3000, 500)
    assert abs(got.sum() + (10.0 + 1.0 + 8.0 / 3.0)) < 1e-3
    assert got[0] > 0.0 and abs(got[1]) < 0.05


def test_spectrum_refuses_a_diverging_orbit() -> None:
    """Make sure that a growing linear system past the bound raises.

    Reference: ``e^(r T)`` with r = 1, T = 100 is 2.7e43, above the bound.
    """
    with pytest.raises(orbits.OrbitDivergence):
        lyapunov.lyapunov_spectrum(_linear_spec((1.0, -1.0)), 0.5, 200, 0)


def test_kaplan_yorke_values() -> None:
    """Make sure that the Kaplan-Yorke dimension equals hand arithmetic.

    Reference: the Lorenz-63 literature spectrum (0.9056, 0, -14.5723) gives
    2 + 0.9056 / 14.5723 = 2.06215. The quoted four-exponent spectrum of the
    researcher note gives 3 + 0.131 / 25.188. The edge cases follow from the
    definition. Tolerance 1e-12 (a few operations in float64).
    """
    lorenz = np.array([0.9056, 0.0, -14.5723])
    assert lyapunov.kaplan_yorke(lorenz) == pytest.approx(
        2.0 + 0.9056 / 14.5723, abs=1e-12
    )
    hyper = np.array([0.112, 0.019, 0.0, -25.188])
    assert lyapunov.kaplan_yorke(hyper) == pytest.approx(
        3.0 + 0.131 / 25.188, abs=1e-12
    )
    assert lyapunov.kaplan_yorke(np.array([-1.0, -2.0])) == 0.0
    assert lyapunov.kaplan_yorke(np.array([1.0, 0.5])) == 2.0
