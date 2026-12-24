"""Test the pure functions of ``examples/first_forecast.py``.

The references are independent of the example: the vertex of a parabola that
is known in closed form, a search over a grid of weights, and a hand-sorted
set of moments.
"""

import numpy as np
import pytest

from examples.first_forecast import Conditions, best_mix, group_moments

pytestmark = pytest.mark.unit


def test_best_mix_opposite_errors():
    """Errors of opposite sign cancel at a weight that is known exactly.

    With errors 1 (match) and -3 (equations), ``w - 3 (1 - w) = 0`` gives
    ``w = 3/4``. The numbers are exact in binary, so the test allows only
    round-off.
    """
    match, equations = np.full((1, 4), 1.0), np.full((1, 4), -3.0)
    assert best_mix(match, equations) == pytest.approx([0.75], abs=1e-15)


def test_best_mix_matches_grid():
    """No weight on a grid has a lower squared error than the formula."""
    rng = np.random.default_rng(0)
    match, equations = rng.standard_normal((2, 20, 50))
    equations *= np.linspace(0.05, 5, 20)[:, None]  # Reaches both limits.
    grid = np.linspace(0, 1, 1001)[:, None, None]

    def loss(weight: np.ndarray) -> np.ndarray:
        """Return the mean squared error of the mix at each moment."""
        return ((weight * match + (1 - weight) * equations) ** 2).mean(axis=-1)

    weight = best_mix(match, equations)
    assert (loss(weight[:, None]) <= loss(grid).min(axis=0) + 1e-14).all()


def test_best_mix_limits():
    """The weight stays at 0 or 1 when one forecast is better alone."""
    match = np.array([[2.0, 2.0], [1.0, 1.0]])
    equations = np.array([[1.0, 1.0], [2.0, 2.0]])
    assert best_mix(match, equations).tolist() == [0.0, 1.0]


def test_group_moments_order():
    """Each group number agrees with its name in ``GROUP_NAMES``."""
    conditions = Conditions(
        instability=np.array([0.0, 0.0, 1.0, 1.0]),
        recurrence=np.array([0.0, 1.0, 0.0, 1.0]),
        observability=np.array([1.0, 0.0, 0.0, 1.0]),
        noise_sensitivity=np.zeros(4),
    )
    assert group_moments(conditions).tolist() == [0, 1, 2, 3]
