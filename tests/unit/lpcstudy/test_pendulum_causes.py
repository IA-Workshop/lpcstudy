"""Check the names and the repairs of the pendulum errors."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from lpcstudy.survey import pendulum_forecast as forecast
from lpcstudy.survey import pendulum_names as names
from lpcstudy.survey import pendulum_repairs as repairs
from lpcstudy.survey.pendulum import FRAME_TIME

CONSTANTS = np.array(
    [9.788, 0.7352, 678.7, 68.38, 0.2, 0.06, 0.8, 0.4, -0.008, -0.012]
)
STATES = np.array([[2.5, 3.1, 1.0, -2.0], [-2.0, 1.0, 3.0, 5.0]])
SCALE = np.array([0.01, 0.02])


@pytest.fixture(scope="module")
def sources() -> tuple:
    """Return the predictions for two start states."""
    return repairs.predict_sources(STATES, CONSTANTS, SCALE)


def test_the_usual_value_leaves_the_launch_out() -> None:
    """Three launches: the medians of the other two are means by hand."""
    usual = names.usual_value(np.array([[1.0], [3.0], [8.0]]))
    np.testing.assert_array_equal(usual[:, 0], [5.5, 4.5, 2.0])


def test_the_odds_follow_the_normal_law() -> None:
    """With equal shares the odds are those of a normal value beyond 1 sigma.

    The value 0.317311 is from a table of the normal distribution.
    """
    assert names.equation_odds(np.array(0.5)) == pytest.approx(
        0.317311, abs=1e-6
    )


def test_both_rules_need_a_clear_case() -> None:
    """Values between the limits get no name."""
    values = np.array([0.1, 0.5, 0.9])
    for rule in (names.name_share, names.name_odds):
        np.testing.assert_array_equal(rule(values), [0, names.CANNOT_TELL, 1])


def test_the_share_finds_planted_pushes() -> None:
    """Errors with a known variance from pushes give back their share.

    The strength is a median over 60,000 values, minus one launch. The standard
    error of a median of chi-square is 2.3 / sqrt(60,000) = 0.9% of its mean.
    The noise of the readings, averaged over 50 draws, adds 2%. So the share,
    which is 0.8, is within 0.01.
    """
    rng = np.random.default_rng(0)
    shape = (60, 1000)
    law, push = np.ones(shape), np.ones(shape)
    error = rng.normal(size=(*shape, 50)) + 2 * rng.normal(size=(*shape, 1))
    share = names.equation_share(error, law, push)
    np.testing.assert_allclose(share, 0.8, atol=0.01)


def test_the_amplifier_is_the_factor_that_stands_out() -> None:
    """A planted factor gets the name, and two equal ones get none."""
    factors = np.ones((5, 4, 3))
    factors[0, 1, 2] = 3.0
    factors[0, 2, :2] = 3.0
    found = names.name_amplifier(factors, factors.prod(axis=-1))
    assert found[0].tolist() == [
        names.NOT_LARGE,
        names.AMPLIFIERS.index("alignment"),
        names.CANNOT_TELL,
        names.NOT_LARGE,
    ]


def test_the_score_counts_the_right_names() -> None:
    """Count four moments by hand: three names, two right, one not told."""
    given = np.array([[0, 1], [1, names.CANNOT_TELL]])
    repaired = np.array([[[1, 2], [1, 2]], [[2, 1], [1, 2]]])
    score = names.score_names(given, repaired, ("a", "b"))
    assert score["right"] == pytest.approx(2 / 3)
    assert score["best_single"] == pytest.approx(2 / 3)
    assert score["named"] == {"a": 1, "b": 2, "cannot tell": 1}


def test_a_push_is_partly_absorbed_by_the_fit(sources) -> None:
    """Compare with a least-squares fit of the readings of each push.

    Both solve the same linear problem. The condition number of the normal
    equations is below 1e8, so they agree to 1e-6.
    """
    predicted, slopes, _ = sources
    for state, slope in enumerate(slopes):
        seen = slope[repairs.READINGS, :2] / SCALE[:, None]
        total = 0.0
        for frame in range(repairs.SPAN):
            push = np.linalg.inv(slope[frame])[:, 2:] * np.sqrt(FRAME_TIME)
            felt = (repairs.READINGS > frame)[:, None, None] * (seen @ push)
            start = np.linalg.lstsq(
                seen.reshape(-1, 4), felt.reshape(-1, 2), rcond=None
            )[0]
            total += ((slope[repairs.SPAN, 1] @ (push - start)) ** 2).sum()
        assert predicted["push"][state] == pytest.approx(
            np.sqrt(total), rel=1e-6
        )


def test_a_usual_moment_needs_no_repair(sources) -> None:
    """Repairs to the present values change nothing, and a smaller size helps.

    The factors multiply to the law exactly, up to rounding.
    """
    predicted, slopes, covariance = sources
    spread = np.array([1.0, 2.0, 5.0, 9.0])
    path = repairs.run_orbits(STATES, CONSTANTS)
    parts = repairs._present_error(slopes, covariance, spread)
    arrays = {f"film0.01_{k}": v[:1] for k, v in parts.items()} | {
        "film0.01_law": predicted["law"][:1],
        "present": path[:1, forecast.PRESENT],
        "future": path[:1, forecast.PRESENT :, 1],
        "spread": spread,
    }
    factors = repairs.split_law(arrays, 0.01)
    np.testing.assert_allclose(
        factors.prod(axis=1), predicted["law"][:1], rtol=1e-12
    )
    usual = factors[0] * (1 + 1e-12)
    errors = repairs.repair_amplifiers(arrays, CONSTANTS, 0.01, usual, 0)
    np.testing.assert_allclose(errors, errors[0, 0], rtol=1e-6)
    smaller = repairs.repair_amplifiers(
        arrays, CONSTANTS, 0.01, usual * [0.1, 1, 1], 0
    )
    assert smaller[0, 1] < 0.2 * smaller[0, 0]


def test_orbits_start_at_the_given_states() -> None:
    """The path has the start, and one state for each later frame."""
    path = repairs.run_orbits(STATES, CONSTANTS)
    assert path.shape == (2, repairs.SPAN + 1, 4)
    np.testing.assert_array_equal(path[:, 0], jnp.array(STATES))
