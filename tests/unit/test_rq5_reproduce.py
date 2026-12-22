"""Tests of the summation bound in ``tools/rq5_reproduce.py``.

The reproduction rule compares regrouped moments with a reference. A change
of the order of a float64 sum changes the last bits, so the rule accepts a
difference within a summation bound. See AM-6b (regrouped moments) in
docs/agent/notes/rq5/plan-master.md.

Reference: ``math.fsum`` (exactly rounded sum) and the textbook bound
``|fl(sum) - sum| <= gamma_{n-1} sum|x|`` for a recursive sum (Higham, ch. 4).
Two summation orders differ by at most twice that. Tolerance: none beyond the
bound itself. The data are fixed-seed draws and the check is a deterministic
inequality, so there is no Monte Carlo error.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from lpcstudy.data import make_rng

PATH = Path(__file__).resolve().parents[2] / "tools" / "rq5_reproduce.py"
SPEC = importlib.util.spec_from_file_location("rq5_reproduce", PATH)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

TERMS = 200


def test_sum_bound_value() -> None:
    """The bound equals 2 n u / (1 - n u) for n = 200, u = 2**-53."""
    k = TERMS * 2.0**-53
    assert tool.sum_bound(TERMS) == 2 * k / (1 - k)
    assert 4.4e-14 < tool.sum_bound(TERMS) < 4.5e-14


def test_regrouped_means_within_bound() -> None:
    """Sequential, blocked and reversed means agree within the bound."""
    rng = make_rng(11, "test", "rq5_reproduce")
    x = rng.standard_normal((500, TERMS)) ** 2
    exact = np.array([math.fsum(row) / TERMS for row in x])
    flat = x.mean(axis=1)
    blocked = x.reshape(500, 8, -1).mean(axis=2).mean(axis=1)
    reverse = x[:, ::-1].mean(axis=1)
    for other in (flat, blocked, reverse):
        out = tool.bounded(other, exact, exact, TERMS)
        assert out["pass"], out


def test_bound_detects_real_difference() -> None:
    """A relative error of 1e-10 exceeds the bound."""
    ref = np.ones(5)
    out = tool.bounded(ref * (1 + 1e-10), ref, ref, TERMS)
    assert not out["pass"] and out["violations"] == 5
