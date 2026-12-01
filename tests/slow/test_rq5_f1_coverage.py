"""T12: coverage and size of the one-sided 95 % bound of the paired F1 bootstrap.

Reference: a confusion model with four balanced classes. A true class is
predicted correctly with probability 1 - f and otherwise as a uniform other
class. Then recall = precision = 1 - f for every class, so the population
macro-F1 is 1 - f exactly (AM-29: analytic). Predictions are paired and
nested: the LPC model errs where a shared uniform draw u < 0.2, the empirical
model where u < 0.4, so the population difference is 0.2.

Coverage: 2 seeds of 100 states, 4 draws, R = 400, B = 400; accept coverage in
[0.917, 0.983], the nominal 0.95 plus or minus 3 Monte Carlo SE
(sqrt(0.95 * 0.05 / 400) = 0.0109). Null (AM-29): flip rate 0.3 for both
models, the empirical prediction equal to the LPC one with probability 0.5 and
independent otherwise, one seed of 200 states (50 per class), 4 draws, R = 400;
accept a rejection rate of at most 0.083 (0.05 + 3 SE, SE = 0.0109). The
finite-sample bias of the plug-in F1 is of order 1/n and below the SE.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.data import make_rng
from lpcstudy.rq5 import diagnosis

LABELS = np.asarray(diagnosis.CATEGORIES)
R = 400
B = 400
MASTER = 20261115


def _wrong(rng: np.random.Generator, truth: np.ndarray) -> np.ndarray:
    return (truth + rng.integers(1, 4, truth.shape)) % 4


def _sample(rng, n_seeds, n_states, draws, flip_lpc, flip_emp, tie):
    state = np.tile(np.repeat(np.arange(n_states), draws), n_seeds)
    seed = np.repeat(np.arange(n_seeds), n_states * draws)
    classes = np.concatenate(
        [rng.permutation(np.arange(n_states) % 4) for _ in range(n_seeds)]
    )
    truth = np.repeat(classes, draws)
    u = rng.random(truth.shape)
    lpc = np.where(u < flip_lpc, _wrong(rng, truth), truth)
    if tie is None:
        emp = np.where(u < flip_emp, _wrong(rng, truth), truth)
    else:
        v = rng.random(truth.shape)
        own = np.where(v < flip_emp, _wrong(rng, truth), truth)
        emp = np.where(rng.random(truth.shape) < tie, lpc, own)
    return truth, lpc, emp, state, seed, n_states


def _lower(sample, rep, seed_count) -> float:
    truth, lpc, emp, state, seed, n_states = sample
    boot = diagnosis.paired_f1_bootstrap(
        LABELS[truth], LABELS[lpc], LABELS[emp], state, seed, n_states,
        MASTER + rep, "synthetic", tuple(f"S{i}" for i in range(seed_count)),
        n_resamples=B, block=5,
    )
    return float(np.quantile(boot.delta, 0.05))


@pytest.mark.slow(reason="R = 400 replications of a B = 400 bootstrap")
def test_coverage_of_lower_bound() -> None:
    """The lower 5 % bound covers the analytic difference 0.2 at 0.95 +- 0.033."""
    rng = make_rng(MASTER, "test", "f1-coverage")
    covered = sum(
        _lower(_sample(rng, 2, 100, 4, 0.2, 0.4, None), r, 2) <= 0.2
        for r in range(R)
    )
    assert 0.917 <= covered / R <= 0.983


@pytest.mark.slow(reason="R = 400 replications of a B = 400 bootstrap")
def test_null_rejection_rate() -> None:
    """With equal flip rates the bound exceeds 0 in at most 8.3 % of replications."""
    rng = make_rng(MASTER, "test", "f1-null")
    rejected = sum(
        _lower(_sample(rng, 1, 200, 4, 0.3, 0.3, 0.5), r, 1) > 0.0
        for r in range(R)
    )
    assert rejected / R <= 0.083
