"""Tests of ``HybridResult.errors`` in ``lpcstudy/rq5/baseline.py``.

Reference: the blend ``w e_CP + (1 - w) e_PLP`` written out by hand on a
three-element example, exact in floating point for the dyadic values used
(tolerance zero). ``run_hybrid`` itself is checked against the pipeline path in
``tests/integration/test_rq5_smoke.py`` (R5).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lpcstudy.rq5.baseline import HybridResult

CP = np.array([[[1.0, 2.0, 4.0]]])
PLP = np.array([[[3.0, 0.0, -4.0]]])


def make_result() -> HybridResult:
    """Return a result with hand-set errors and weights."""
    evals = SimpleNamespace(cp_err=CP, plp_err=PLP)
    cell = SimpleNamespace(splits={"test": SimpleNamespace(evals=evals)})
    weights = {
        "A0": np.ones((1, 1, 3)),
        "A1": np.zeros((1, 1, 3)),
        "A5": np.array([[[0.5, 0.25, 0.75]]]),
    }
    return HybridResult(cell=cell, rules=None, weights=weights)  # type: ignore[arg-type]


def test_blend_by_hand() -> None:
    """A5 blends as 0.5*1+0.5*3, 0.25*2+0.75*0 and 0.75*4-0.25*4."""
    out = make_result().errors("A5")
    assert np.array_equal(out, np.array([[[2.0, 0.5, 2.0]]]))


def test_pure_rules() -> None:
    """A0 returns the CP error and A1 the PLP error."""
    result = make_result()
    assert np.array_equal(result.errors("A0"), CP)
    assert np.array_equal(result.errors("A1"), PLP)


def test_unknown_rule() -> None:
    """An unknown rule label raises."""
    with pytest.raises(KeyError, match="unknown rule"):
        make_result().errors("A9")
