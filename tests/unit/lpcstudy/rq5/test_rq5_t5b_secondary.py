"""Tests of ``lpcstudy.rq5.t5b_secondary``: the relabeling and the shapes.

The module holds secondary analyses of the failure-diagnosis test. See test
T5b in docs/agent/notes/rq5/plan-t5bde.md, section 2.3.
"""

from __future__ import annotations

import numpy as np

from lpcstudy.rq5.t5b_secondary import binary_table, without_residual
from lpcstudy.rq5.t5b_train import OriginTable


def _table() -> OriginTable:
    """Return a one-origin table with each category code and a ramp."""
    codes = np.array([[0, 1, 2, 3, -1]])
    return OriginTable(
        codes=codes, status={}, profile=np.zeros((1, 5, 4)),
        history=np.zeros((1, 5, 3)), shared=np.arange(30.0).reshape(1, 5, 6),
        taps=(2, 1),
    )


def test_binary_relabel_matches_the_category_table() -> None:
    """Make sure that the two binary labels follow the category table.

    CP-responsive is A or C, and PLP-responsive is B or C. Other categories
    stay out. Reference: the category table of the protocol PDF, written
    out by hand (A analog, B reconstruction, C both, D neither). Exact
    integer comparison.
    """
    table = _table()
    assert binary_table(table, "cp").codes.tolist() == [[0, 3, 0, 3, -1]]
    assert binary_table(table, "plp").codes.tolist() == [[3, 0, 0, 3, -1]]


def test_without_residual_keeps_only_the_condition_columns() -> None:
    """Make sure that without the residual block the two shared columns stay.

    The two columns are the last two shared columns. Reference: slices of a
    manufactured ramp. Exact.
    """
    table = _table()
    assert without_residual(table).shared.shape == (1, 5, 2)
    assert np.array_equal(without_residual(table).shared, table.shared[..., 4:])
