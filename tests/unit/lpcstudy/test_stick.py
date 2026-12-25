"""Check the swinging-stick test on drawn images and simulated clips."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from lpcstudy.survey import (
    stick,
    stick_fit,
    stick_forecast,
    stick_images,
    stick_rules,
    stick_theory,
)

IDEAL = np.zeros(stick.CONSTANTS)
IDEAL[:6] = [6.0, 0.05, 0.7, 25.0, 0.1, 3.0]
CONSTANTS = IDEAL.copy()
CONSTANTS[6 : stick.MECHANICAL] = [
    0.05,
    0.05,
    0.02,
    0.01,
    0.02,
    0.1,
    0.05,
    0.01,
]
CONSTANTS[stick.MECHANICAL : stick.TORQUES] = 0.8 * np.sin(2 * stick.KNOTS)
CONSTANTS[stick.TORQUES :] = 0.001 * np.cos(np.arange(2 * stick.ERROR_SHAPES))


def simulate(start: np.ndarray, constants: np.ndarray, frames: int):
    """Return the states of one simulated clip."""
    path = stick.orbit(jnp.array(start), jnp.array(constants), frames)
    return np.asarray(path)


@pytest.fixture(scope="module")
def clips() -> list[stick.Clip]:
    """Simulate six clips with the noise of the camera."""
    rng = np.random.default_rng(0)
    made = []
    for _ in range(6):
        start = np.r_[rng.uniform(-3, 3, 2), rng.normal(0, 4, 2)]
        path = simulate(start, CONSTANTS, 1211)
        angles = np.asarray(stick.read_angles(path, CONSTANTS))
        noise = stick_forecast.CAMERA_NOISE * rng.normal(size=angles.shape)
        made.append(stick.make_clip(angles + noise))
    return made


def energy(path: np.ndarray) -> np.ndarray:
    """Return the energy that belongs to ``IDEAL``."""
    angle_1, angle_2, speed_1, speed_2 = path.T
    inertia, coupling, sine_1, cosine_1, sine_2, cosine_2 = IDEAL[:6]
    return (
        inertia * speed_1**2 / 2
        + speed_2**2 / 2
        + coupling * np.cos(angle_2 - angle_1) * speed_1 * speed_2
        - sine_1 * np.cos(angle_1)
        + cosine_1 * np.sin(angle_1)
        - sine_2 * np.cos(angle_2)
        + cosine_2 * np.sin(angle_2)
    )


def test_energy_is_constant_without_friction() -> None:
    """The field conserves the energy of its own Lagrangian.

    RK4 has order 4. At 60 steps per second the drift over 10 s stays below
    1e-4 of the gravity energy.
    """
    path = simulate(np.array([1.0, 0.5, 2.0, -3.0]), IDEAL, 600)
    assert np.ptp(energy(path)) < 1e-4 * IDEAL[3]


def test_air_drag_takes_the_power_of_its_forces() -> None:
    """The energy falls by the drag force times the air speed, at each place.

    The speeds come from the positions of the places, by finite differences,
    so this checks the torque on both sticks. The trapezoid rule at 60 images
    per second has a relative error of about (4 / 60)^2 / 12 = 4e-4.
    """
    constants = IDEAL.copy()
    constants[12] = 0.5
    path = simulate(np.array([1.0, 0.5, 2.0, -3.0]), constants, 120)
    small = 1e-6
    ahead = path[:, :2] + small * path[:, 2:]

    def places(angles: np.ndarray) -> np.ndarray:
        """Return the complex positions of the places on stick 2."""
        hinge = -stick.HINGE_ARM * np.exp(1j * angles[:, :1])
        return hinge + stick.PLACES * np.exp(1j * angles[:, 1:])

    velocity = (places(ahead) - places(path[:, :2])) / small
    across = (velocity * np.exp(-1j * path[:, 1:2])).imag
    power = 0.5 * (across**2).mean(axis=1)
    lost = np.trapezoid(power, dx=stick.FRAME_TIME)
    taken = energy(path)[0] - energy(path)[-1]
    assert taken == pytest.approx(lost, rel=2e-3)


def test_pull_between_the_sticks_has_no_net_torque() -> None:
    """The pull acts on both sticks with opposite sign.

    With no coupling the inertia matrix is diagonal, so the change of
    momentum of both sticks must cancel. The spline passes through its knots.
    """
    knot = 20
    pulled = IDEAL.copy()
    pulled[1] = 0
    without = jnp.array(pulled)
    pulled[stick.MECHANICAL + knot] = 1.0
    state = jnp.array([0.4, 0.4 + stick.KNOTS[knot], 0.0, 0.0])
    change = stick.field(state, jnp.array(pulled)) - stick.field(state, without)
    # Linear interpolation of the table errs by less than its curvature term.
    assert float(change[3]) == pytest.approx(-1.0, abs=2e-3)
    assert float(IDEAL[0] * change[2] + change[3]) == pytest.approx(
        0, abs=1e-12
    )


def test_the_reader_finds_drawn_angles() -> None:
    """Angles of drawn images come back.

    Brightness noise of 2 units on the 60 or so edge pixels of a stick with a
    slope of about 100 units per pixel gives 0.0002 rad. The limit is 10 times
    that, because the calibration also has an error.
    """
    rng = np.random.default_rng(2)
    time = np.arange(240) / 60
    angles = np.stack([0.5 + 2 * np.sin(2 * time), 1 + 3 * time], axis=1)
    empty = np.full((128, 128), 60.0)
    drawn = [stick_images.draw(stick_images.Scene(), x, empty) for x in angles]
    noise = rng.normal(0, 2, (len(drawn), 128, 128))
    images = (np.stack(drawn) + noise).astype(np.float32)
    found = stick_images.read_angles(images)
    assert not found.misread.any()
    error = stick_images.wrap(found.angles - angles)
    assert np.sqrt((error**2).mean(axis=0)).max() < 2e-3


def test_a_jump_is_a_misread() -> None:
    """One wrong image changes two steps."""
    angles = np.cumsum(np.full((50, 2), 0.02), axis=0)
    angles[20, 1] += 0.3
    assert np.flatnonzero(stick_images.find_misreads(angles)).tolist() == [
        20,
        21,
    ]


def test_reserved_clip_is_not_read(tmp_path) -> None:
    """The refusal comes before a file is opened."""
    with pytest.raises(PermissionError):
        stick_images.load_images(tmp_path, 41)


def test_the_fit_recovers_the_forces(clips) -> None:
    """Compare the forces, because some constants can replace each other.

    The camera noise gives an error of a speed of about 0.004 and 0.008 rad/s.
    The unexplained variance must be near that of this noise in a difference
    of two speeds. The limit is twice that, because two sticks share errors.
    """
    constants = stick_fit.fit_constants(clips)
    np.testing.assert_allclose(
        constants[[0, 3, 5]], CONSTANTS[[0, 3, 5]], rtol=0.02
    )
    missing = 1 - stick_fit.explained_changes(clips, constants)
    speeds = np.concatenate(
        [x.states[60:, 2:] - x.states[:-60, 2:] for x in clips]
    )
    limit = 2 * 2 * np.array([0.004, 0.008]) ** 2 / speeds.var(axis=0)
    assert (missing < limit).all()


def test_the_law_predicts_errors_of_exact_equations(clips) -> None:
    """Exact equations give a misfit of 1 and the predicted error.

    A misfit has 10 degrees of freedom and 240 draws, but six film windows
    share their camera noise. Noise of 0.003 rad keeps the errors linear. The
    ratio is a median of six, each known to 1 / sqrt(2 * 39) = 11%, and draw 1
    moves the prediction, so 30% is about three standard errors.
    """
    typical, _ = stick_forecast.usual_moment(clips[1:], CONSTANTS, 0.003)
    result = stick_forecast.forecast_clip(
        clips[0],
        stick_forecast.Library(clips[1:]),
        CONSTANTS,
        seed=3,
        noise=0.003,
        typical=typical,
    )
    assert np.median(result.misfit) == pytest.approx(1.0, abs=0.15)
    assert np.median(result.size() / result.law) == pytest.approx(1.0, abs=0.3)
    np.testing.assert_allclose(result.factors.prod(axis=1), result.law)


def test_the_fit_recovers_fast_motions() -> None:
    """Fast motions have wrong minima, so each cost must be the lowest.

    The cost at the true state bounds the cost at the best fit from above.
    """
    starts = np.array([[0.5, 2.0, 5.0, -7.5], [-1.0, 0.3, -5.0, 7.0]])
    paths = stick_forecast.run(starts, CONSTANTS, stick_theory.PRESENT)
    shown = np.asarray(stick.read_angles(paths, CONSTANTS))
    exact = shown[:, stick_theory.READING_FRAMES].reshape(2, -1)
    noise = 0.03 * np.random.default_rng(5).normal(size=(2, 8, 14))
    near = simulate(np.array([1.0, 1.0, 3.0, -3.0]), CONSTANTS, 1211)
    library = stick_forecast.Library([stick.make_clip(near[:, :2])])
    readings = (exact[:, None] + noise).reshape(-1, 14)
    _, cost, _ = stick_forecast.fit_states(
        readings, library, CONSTANTS, np.full(2, 0.03)
    )
    true_cost = ((noise / 0.03) ** 2).sum(axis=2).ravel()
    assert (cost <= true_cost * (1 + 1e-9)).all()


def test_push_strength_is_recovered() -> None:
    """Errors drawn with strength 0.4 give 0.4.

    The median of the squares has a relative error of 2% at 10,000 samples.
    """
    rng = np.random.default_rng(4)
    push = rng.uniform(0.5, 2, 10_000)
    error = np.abs(0.4 * push * rng.normal(size=push.size))
    assert stick_theory.push_strength(error, push) == pytest.approx(
        0.4, rel=0.05
    )


def test_source_odds_are_even_at_the_median() -> None:
    """A normal variable exceeds 0.6745 standard deviations half the time."""
    assert stick_theory.equation_odds(0.6745, 1.0, 1.0) == pytest.approx(
        0.5, abs=1e-4
    )


def test_confirmed_names_are_counted() -> None:
    """Count by hand: 60 named, 48 right, commonest true name 36 of 60."""
    names = np.r_[np.zeros(30), np.ones(30), np.full(12, -1)].astype(int)
    truths = np.r_[
        np.zeros(27), np.ones(3), np.zeros(9), np.ones(21), np.zeros(12)
    ]
    found = stick_rules._confirm(
        names.reshape(12, 6),
        truths.astype(int).reshape(12, 6),
        np.arange(12)[None],
    )
    assert (found["named"], found["cannot_tell"]) == (60, 12)
    assert found["confirmed"] == pytest.approx(48 / 60)
    assert found["commonest"] == pytest.approx(36 / 60)
    assert found["verdict"] == "pass"


def test_few_names_give_no_verdict() -> None:
    """Fewer than 40 named moments are not judged."""
    names = np.zeros((6, 6), dtype=int)
    assert (
        stick_rules._confirm(names, names, np.arange(6)[None])["verdict"]
        == "no verdict"
    )
