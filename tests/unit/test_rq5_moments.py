"""Tests of ``lpcstudy/rq5/moments.py`` combination logic (A2, synthetic part).

Reference: NumPy means over the draw axis of synthetic per-draw arrays, which
are independent of the grouping code. Tolerance: a group mean of ``G`` equal
group means differs from the one-pass mean by summation order only, at most
``log2(M) * eps64`` relative per term, about 2e-15 at ``M = 800``; the bound
1e-13 relative to the mean absolute term leaves a 50-fold margin. The
smoke-pipeline half of A2 is in ``tests/integration/test_rq5_smoke.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from lpcstudy.rq5.moments import ADDITIVE, GroupMoments, combine_groups

N_STATES, N_DRAWS, N_GROUPS, N_HORIZONS = 6, 800, 8, 5
SIZE = N_DRAWS // N_GROUPS


def cut(array: np.ndarray) -> np.ndarray:
    """Reshape per-draw ``(n, M, nH)`` into ``(n, G, size, nH)``."""
    return array.reshape(N_STATES, N_GROUPS, SIZE, N_HORIZONS)


def synthetic() -> tuple[GroupMoments, np.ndarray, np.ndarray]:
    """Return grouped moments built from per-draw errors, and the errors."""
    rng = np.random.default_rng(11)
    cp = rng.standard_normal((N_STATES, N_DRAWS, N_HORIZONS))
    plp = 0.5 * cp + rng.standard_normal(cp.shape)
    moments = {
        "mean_cp": cut(cp).mean(axis=2),
        "mean_plp": cut(plp).mean(axis=2),
        "sq_cp": (cut(cp) ** 2).mean(axis=2),
        "sq_plp": (cut(plp) ** 2).mean(axis=2),
        "cross": (cut(cp) * cut(plp)).mean(axis=2),
    }
    seed_sq = rng.uniform(0.5, 2.0, (N_STATES, N_GROUPS))
    grouped = GroupMoments(
        horizons=np.arange(1, N_HORIZONS + 1),
        moments=moments,
        analog_seed_sq=seed_sq,
        est_seed_sq=2 * seed_sq,
        noise_sens=seed_sq,
        handled=np.zeros((N_STATES, 8), dtype=np.int64),
        clip_entries={},
        group_size=SIZE,
    )
    return grouped, cp, plp


def test_group_mean_matches_one_pass() -> None:
    """All-group combination equals the one-pass means of the draws."""
    grouped, cp, plp = synthetic()
    out = combine_groups(grouped)
    scale = np.mean(np.abs(cp * plp), axis=1)
    assert np.all(np.abs(out["cross"] - (cp * plp).mean(axis=1)) <= 1e-13 * scale)
    for name, ref in (("sq_cp", cp**2), ("sq_plp", plp**2), ("mean_cp", cp)):
        err = np.abs(out[name] - ref.mean(axis=1))
        assert np.all(err <= 1e-13 * np.mean(np.abs(ref), axis=1))


def test_seed_is_root_of_mean_square() -> None:
    """The combined seed is the root of the mean of the group squares."""
    grouped, _, _ = synthetic()
    out = combine_groups(grouped)
    expected = np.sqrt(grouped.analog_seed_sq.mean(axis=1))
    assert np.array_equal(out["analog_seed"], expected)


def test_leave_one_group_out() -> None:
    """Dropping a group gives the mean of the other seven."""
    grouped, cp, plp = synthetic()
    keep = np.ones(N_GROUPS, dtype=bool)
    keep[3] = False
    rows = np.r_[0 : 3 * SIZE, 4 * SIZE : N_DRAWS]
    out = combine_groups(grouped, keep)
    ref = (cp[:, rows] * plp[:, rows]).mean(axis=1)
    scale = np.mean(np.abs(cp[:, rows] * plp[:, rows]), axis=1)
    assert np.all(np.abs(out["cross"] - ref) <= 1e-13 * scale)


def test_one_group_is_identity() -> None:
    """A single group combines to itself exactly."""
    grouped, _, _ = synthetic()
    keep = np.zeros(N_GROUPS, dtype=bool)
    keep[2] = True
    out = combine_groups(grouped, keep)
    for name in ADDITIVE:
        assert np.array_equal(out[name], grouped.moments[name][:, 2])


@pytest.mark.parametrize("bad", [np.zeros(N_GROUPS), np.ones(3)])
def test_bad_mask_refused(bad: np.ndarray) -> None:
    """An empty or wrong-length mask raises."""
    grouped, _, _ = synthetic()
    with pytest.raises(ValueError, match="at least one"):
        combine_groups(grouped, bad)
