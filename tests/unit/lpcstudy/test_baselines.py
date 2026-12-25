"""Test ``lpcstudy.causes.baselines``: the earlier published methods."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lpc.causes.hindcast import PastMisses
from lpc.randomness import make_rng
from lpcstudy.causes.baselines import (
    BLAMES,
    SIZES,
    compare_baselines,
    inconsistent_share,
    neighbor_amplification,
)


def test_neighbor_amplification_follows_the_definition() -> None:
    """The value equals equations 13 to 17 of the paper, written as sums.

    Reference: the sum over the six pairs of the four nearest stored delay
    vectors. The factor 2 / (3 * 4) of equation 16 is one over their number. The library is a random series, for which the formula also holds.
    One division per value, so 1e-10 covers rounding.
    """
    rng = make_rng(51, "baselines-test")
    series = rng.normal(size=400)
    context = SimpleNamespace(
        library_clean=series,
        library_unit_noise=np.zeros(400),
        delay=2,
        embed_dim=3,
        library_admissible=lambda size, horizon: np.arange(4, 4 + size),
    )
    bench = SimpleNamespace(
        ctx=context,
        setup=SimpleNamespace(noise=0.0),
        sizes=SimpleNamespace(library=300),
        horizon=7,
    )
    present = rng.normal(size=(5, 3))
    times = np.arange(4, 304)
    stored = np.stack([series[times - 2 * k] for k in range(3)], axis=1)
    got = neighbor_amplification(bench, present)
    for i in range(5):
        near = np.argsort(np.sum((stored - present[i]) ** 2, axis=1))[:4]
        ahead = series[times[near] + 7]
        spread = sum((v - sum(ahead) / 4) ** 2 for v in ahead) / 4
        pairs = [
            np.sum((stored[a] - stored[b]) ** 2)
            for a in near
            for b in near
            if a < b
        ]
        want = np.sqrt(spread / (2 / (3 * 4) * sum(pairs)))
        assert got[i] == pytest.approx(want, rel=1e-10)


def test_consistency_counts_unexplained_misses() -> None:
    """The share is counted by hand (exact).

    The spread is 0.4 and the noise 0.3, so the bound is 3 (0.4 + 0.3) = 2.1.
    """
    record = PastMisses(
        states=np.zeros((4, 2)),
        misses=np.array([2.0, -2.2, 0.1, 5.0]),
        variances=np.full(4, 0.4**2 + 0.3**2),
    )
    share = inconsistent_share(record, np.zeros((1, 2)), 0.3, 4)
    assert share.tolist() == [0.5]


def test_methods_are_compared_at_equal_false_alarms() -> None:
    """A perfect method finds all limited moments, and a random one 5%.

    With 4000 moments the share of the random method has a standard error of
    0.35% from the test moments and as much from the threshold, so 0.025 is
    five standard errors.
    """
    rng = make_rng(52, "baselines-test")
    error = np.exp(rng.normal(size=(4000, 2)))
    limited = np.column_stack([np.zeros(4000, bool), np.ones(4000, bool)])
    arrays = {f"size_{name}": rng.normal(size=(4000, 2)) for name in SIZES}
    arrays |= {f"blame_{name}": rng.normal(size=(4000, 2)) for name in BLAMES}
    arrays |= {"error_base": error, "size_ours": error**2}
    arrays["blame_ours"] = 100.0 * limited
    table = compare_baselines(arrays, limited)
    assert table["size"]["ours"] == pytest.approx([1.0, 1.0])
    assert abs(table["size"]["noise"][0]) < 5 / np.sqrt(4000)
    assert table["blame"]["ours"] == [1.0]
    assert abs(table["blame"]["misfit"][0] - 0.05) < 0.025
