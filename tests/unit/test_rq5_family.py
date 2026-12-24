"""Tests of ``lpcstudy/rq5/family.py``: the Holm step over H5a and H5b.

Reference: hand-computed Holm adjustments for two p-values (the smaller is
doubled, the larger is kept, then a running maximum). Tolerance: 1e-15, as the
values are one product of doubles.
"""

from __future__ import annotations

import pytest

from lpcstudy.rq5.family import holm_family


def test_holm_hand_values() -> None:
    """Make sure that p = (0.03, 0.04) adjusts to (0.06, 0.06).

    Both readings fail at 0.05.
    """
    out = holm_family(0.03, 0.04, 0.08, 2, "DEV-10")
    assert abs(out.adjusted_a - 0.06) < 1e-15
    assert abs(out.adjusted_b - 0.06) < 1e-15
    assert not out.h5a_holds and not out.h5b_holds
    assert out.h5a_unadjusted and out.h5b_unadjusted


def test_holm_passes_and_practical_conjunct() -> None:
    """Make sure that p = (0.01, 0.02) adjusts to (0.02, 0.02).

    H5b also needs delta >= 0.05.
    """
    ok = holm_family(0.01, 0.02, 0.05, 2, "DEV-10")
    assert ok.h5a_holds and ok.h5b_holds
    small = holm_family(0.01, 0.02, 0.049, 2, "DEV-10")
    assert small.h5a_holds and not small.h5b_holds
    assert not small.h5b_unadjusted


def test_inconclusive_sets_p_b_to_one() -> None:
    """One estimable system gives p_b = 1; H5a is adjusted with p_b = 1."""
    out = holm_family(0.01, 0.001, 0.2, 1, "DEV-10")
    assert out.p_b == 1.0 and out.h5b_inconclusive and not out.h5b_holds
    assert abs(out.adjusted_a - 0.02) < 1e-15 and out.h5a_holds
    assert holm_family(0.01, 0.001, float("nan"), 3, "DEV-10").h5b_inconclusive


def test_invalid_p_raises() -> None:
    """A p-value of 0 or above 1 is refused."""
    with pytest.raises(ValueError):
        holm_family(0.0, 0.5, 0.1, 2, "DEV-10")
    with pytest.raises(ValueError):
        holm_family(0.5, 1.5, 0.1, 2, "DEV-10")


def test_pooled_label_names_every_seed() -> None:
    """Make sure that a pooled reading names all five held-out seeds.

    A reading on one seed keeps its id.
    """
    seeds = tuple(f"DEV-{n}" for n in range(10, 15))
    pooled = holm_family(0.03, 0.04, 0.08, 2, seeds)
    assert pooled.label.startswith("DEVELOPMENT (DEV-10/DEV-11/DEV-12/DEV-13/DEV-14)")
    assert holm_family(0.03, 0.04, 0.08, 2, "DEV-10").label.startswith("DEVELOPMENT (DEV-10)")
