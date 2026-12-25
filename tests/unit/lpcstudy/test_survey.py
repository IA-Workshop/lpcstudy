"""Test the preparation of the ``dysts`` systems and of the circuit.

References: the equations of ``dysts`` in NumPy, published exponents of
Lorenz-63 (Sprott: 0.9056, 0, -14.5723), Kirchhoff's laws, and rules written
by hand. The tests skip without the extra package ``dysts``.
"""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpc.systems.stiff import make_stiff_step
from lpcstudy.survey import circuit_split, pendulum_split, stick_split
from lpcstudy.survey.circuit import (
    BOARD,
    circuit_field,
    circuit_spec,
    resistive_base_field,
)

pytest.importorskip("dysts")

from lpcstudy.survey.collection import (  # noqa: E402
    exclusion,
    load_labels,
    new_systems,
)
from lpcstudy.survey.equations import load_flows, make_spec  # noqa: E402
from lpcstudy.survey.numerics import (  # noqa: E402
    check_system,
    drift,
    failures,
)


@pytest.fixture(scope="module")
def labels() -> dict:
    """Return the labels of the collection."""
    return load_labels()


@pytest.fixture(scope="module")
def flows():
    """Return the equations on JAX."""
    return load_flows()


def test_the_unseen_systems_are_left_out(labels) -> None:
    """No list for the survey holds an unseen system of version 4."""
    names = new_systems(labels)
    assert len(names) == 151
    assert exclusion("Lorenz84", labels["Lorenz84"]) == "studied"
    assert exclusion("Thomas", labels["Thomas"]) == "studied"
    assert not {"Lorenz84", "Thomas"} & set(names)


def test_each_field_equals_the_numpy_equations(labels, flows) -> None:
    """Every field agrees with ``dysts`` at three states near its start.

    The two sides do the same operations, so they agree to round-off. The
    limit 1e-10 leaves room for cancellation in long expressions.
    """
    rng = np.random.default_rng(0)
    original = importlib.import_module("dysts.flows")
    for name in new_systems(labels):
        spec = make_spec(flows, name, labels[name])
        system = getattr(original, name)()
        for _ in range(3):
            state = np.asarray(spec.initial_state)
            state = state * (1.0 + 0.05 * rng.standard_normal(spec.dim))
            expected = np.asarray(system.rhs(state, 0.0), float)
            found = np.asarray(
                spec.field_fn(jnp.asarray(state), spec.params)
            )
            scale = np.abs(expected).max()
            assert np.abs(found - expected).max() <= 1e-10 * scale, name


def test_the_load_does_not_change_dysts(flows) -> None:
    """The installed module keeps NumPy."""
    assert importlib.import_module("dysts.flows").np is np
    assert flows.np is jnp


def test_a_system_with_own_parameters_refuses_others(labels, flows) -> None:
    """A changed parameter raises an error and is not ignored."""
    spec = make_spec(flows, "Colpitts", labels["Colpitts"])
    changed = {key: 2.0 * value for key, value in spec.params.items()}
    with pytest.raises(ValueError, match="fixed parameters"):
        spec.field_fn(jnp.asarray(spec.initial_state), changed)


def test_the_check_finds_the_exponents_of_lorenz(
    labels, flows, monkeypatch
) -> None:
    """The exponents equal the published ones within 4 standard errors.

    Four standard errors fail by chance in fewer than 1 of 5,000 runs for
    three values, and the starts are fixed. The added 1e-3 is the
    change that the step limit of rule N1 allows.
    """
    monkeypatch.setattr("lpcstudy.survey.numerics.ORBIT_STEPS", 50_000)
    _, values = check_system(
        make_spec(flows, "Lorenz", labels["Lorenz"]), guess=0.7
    )
    published = np.array([0.9056, 0.0, -14.5723])
    # dysts rounds beta to 2.667; the sum of the exponents is -(1+10+beta).
    published[2] -= 2.667 - 8.0 / 3.0
    gap = np.abs(values["mean"] - published)
    assert np.all(gap <= 4.0 * values["error"] + 1e-3)
    assert failures(values) == []


def test_each_rule_can_fail() -> None:
    """One bad value breaks exactly the rule that names it."""
    good = {
        "mean": [1.0, 0.0, -5.0],
        "error": [0.01, 0.01, 0.01],
        "neutral": 0.0,
        "substeps": 10,
        "step_error": 1e-6,
        "finite": True,
        "drift": 0.01,
    }
    assert failures(good) == []
    bad = {
        "N1 step": {"step_error": 2e-4},
        "N2 orbit": {"drift": 0.3},
        "N3 chaos": {"error": [0.06, 0.01, 0.01]},
        "N4 flow": {"neutral": 0.2},
        "N5 contraction": {"mean": [1.0, 0.0, -1.0]},
    }
    for rule, change in bad.items():
        assert failures(good | change) == [rule]


def test_drift_sees_an_orbit_that_stops() -> None:
    """An orbit that ends at a fixed point has a drift of about 1."""
    wave = np.sin(0.1 * np.arange(10_000))[:, None]
    stopped = wave.copy()
    stopped[-1_000:] = 0.0
    assert drift(wave) < 0.05
    assert drift(stopped) == pytest.approx(1.0, abs=1e-6)


def test_the_circuit_obeys_kirchhoff() -> None:
    """The rates equal the laws of each component in SI units."""
    state = np.array([0.9, 1.5, 0.4, 5.0])
    u1, u2 = state[:2]
    ib, ic = 1e-3 * state[2:]
    si = np.array(
        [
            ((7.0 - u1) / 1250.0 - ib - ic) / 220e-12,
            (ic - 200.0 * ib * np.tanh(u2 / 1.2)) / 5e-12,
            (u1 - 0.6) / 15e-6,
            (u1 - u2) / 220e-6,
        ]
    )
    # V/s to V/us, and A/s to mA/us.
    expected = si * np.array([1e-6, 1e-6, 1e-3, 1e-3])
    found = circuit_field(jnp.asarray(state), BOARD)
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    slower = resistive_base_field(jnp.asarray(state), BOARD | {"rb": 0.015})
    lost = 15.0 * ib / 15e-6 * 1e-3
    np.testing.assert_allclose(found[2] - slower[2], lost, rtol=1e-12)


def test_the_current_scale_does_not_show_in_the_voltage() -> None:
    """A common factor on the currents leaves both voltages unchanged."""
    factor = 1.5
    scaled = dict(BOARD)
    for key in ("c1", "c2"):
        scaled[key] *= factor
    for key in ("r", "l1", "l2"):
        scaled[key] /= factor
    start = jnp.array([0.7, 1.0, 0.5, 3.0])
    units = jnp.array([1.0, 1.0, factor, factor])
    first, second = (
        jax.jit(make_stiff_step(circuit_spec(p, 1e-4), p, 0.04))(s)
        for p, s in ((BOARD, start), (scaled, start * units))
    )
    np.testing.assert_allclose(second, first * units, rtol=1e-9)


def test_reserved_recordings_are_refused() -> None:
    """Board 4 and a third of the runs cannot be opened."""
    reserved = circuit_split.reserved_runs()
    assert len(reserved) == 53 and reserved <= set(range(1, 162))
    with pytest.raises(PermissionError):
        circuit_split.refuse_reserved(4, 1)
    with pytest.raises(PermissionError):
        circuit_split.refuse_reserved(1, min(reserved))
    circuit_split.refuse_reserved(1, 101)


def test_reserved_launches_are_refused() -> None:
    """Seven fixed launches stay closed. The list is the committed draw."""
    reserved = pendulum_split.reserved_launches()
    assert reserved == {0, 5, 8, 11, 13, 16, 19}
    with pytest.raises(PermissionError):
        pendulum_split.refuse_reserved(0)
    pendulum_split.refuse_reserved(1)


def test_reserved_stick_clips_are_fixed_and_refused():
    """The reserved clips are 41 to 68, as the preparation note states."""
    assert stick_split.reserved_clips() == frozenset(range(41, 69))
    for clip in (41, 68):
        with pytest.raises(PermissionError):
            stick_split.refuse_reserved_clip(clip)
    for clip in (40, 69):
        stick_split.refuse_reserved_clip(clip)
