"""Test the joint step of ``lpc.diagnosis.parameter_fit``.

The reference is one dense least-squares problem that holds the states of all
segments and the parameters together, solved by ``numpy.linalg.lstsq``. The
code under test never forms that matrix.
"""

from __future__ import annotations

import numpy as np

from lpc.diagnosis.parameter_fit import _eliminate, _Point, _Problem

SEGMENTS, LENGTH, STATES, PARAMS = 5, 30, 3, 2
PRIOR = 0.7


def random_point() -> tuple[_Problem, _Point]:
    """Return a joint fit with random numbers and the noise level 1."""
    rng = np.random.default_rng(20261225)
    resid = rng.standard_normal((SEGMENTS, LENGTH))
    point = _Point(
        states=np.zeros((SEGMENTS, STATES)),
        change=np.array([0.3, -0.2]),
        resid=resid,
        design=rng.standard_normal((SEGMENTS, LENGTH, STATES + PARAMS)),
        cost=np.sum(resid**2, axis=1),
    )
    return _Problem(resid, np.ones(PARAMS), 1.0, PRIOR, lambda: None), point


def dense_step(point: _Point, members: list[int]) -> np.ndarray:
    """Return the least-squares step: the states, then the parameters."""
    size = len(members) * STATES
    rows = np.zeros((len(members) * LENGTH + PARAMS, size + PARAMS))
    right = np.zeros(len(rows))
    for i, n in enumerate(members):
        block = slice(i * LENGTH, (i + 1) * LENGTH)
        rows[block, i * STATES : (i + 1) * STATES] = point.design[n, :, :STATES]
        rows[block, size:] = point.design[n, :, STATES:]
        right[block] = point.resid[n]
    rows[-PARAMS:, size:] = np.sqrt(PRIOR) * np.eye(PARAMS)
    right[-PARAMS:] = -np.sqrt(PRIOR) * point.change
    return np.linalg.lstsq(rows, right, rcond=None)[0]


def joint_step(
    problem: _Problem, point: _Point, used: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the undamped step of the states and of the parameters."""
    system = _eliminate(problem, point, used, 0.0)
    move = np.linalg.solve(system.matrix, system.rhs)
    solved = system.solved
    return solved[:, :, PARAMS] - solved[:, :, :PARAMS] @ move, move


# The code adds 1e-9 to the diagonal of each state block, against a rounding
# failure. The smallest eigenvalue of a block of 30 random rows is above 1, so
# this changes a step of size below 1 by less than 1e-8. Rounding is far less.
TOLERANCE = 1e-8


def test_elimination_gives_the_dense_least_squares_step() -> None:
    """The step equals that of the dense problem with all unknowns."""
    problem, point = random_point()
    shift, move = joint_step(problem, point, np.ones(SEGMENTS, bool))
    want = dense_step(point, list(range(SEGMENTS)))
    got = np.concatenate([shift.ravel(), move])
    assert np.max(np.abs(got - want)) < TOLERANCE


def test_segment_left_out_does_not_move_the_parameters() -> None:
    """The parameters follow the used segments, and the other state moves."""
    problem, point = random_point()
    used = np.array([True, True, False, True, True])
    shift, move = joint_step(problem, point, used)
    want = dense_step(point, [0, 1, 3, 4])
    got = np.concatenate([shift[used].ravel(), move])
    assert np.max(np.abs(got - want)) < TOLERANCE
    assert np.all(shift[2] != 0.0)


def test_segment_that_failed_has_no_effect() -> None:
    """A segment with an infinite value acts as if it were not there."""
    problem, point = random_point()
    point.design[1, 4, 0] = np.inf
    shift, move = joint_step(problem, point, np.ones(SEGMENTS, bool))
    want = dense_step(point, [0, 2, 3, 4])
    assert np.max(np.abs(move - want[-PARAMS:])) < TOLERANCE
    assert np.all(np.isfinite(shift))
