"""Tests of the progress lines of long runs.

Reference: a clock that the test sets, so the times are known exactly.
"""

from __future__ import annotations

import logging

from lpcstudy import progress


def test_follow_reports_spent_and_left_time(monkeypatch, caplog) -> None:
    """Two of three items took 60 s together, so 30 s are left."""
    clock = iter([0.0, 20.0, 60.0, 150.0])
    monkeypatch.setattr(progress.time, "perf_counter", lambda: next(clock))
    caplog.set_level(logging.INFO, logger="lpcstudy")
    items = list(progress.follow([1, 2, 3], "fits", ["a", "b", "c"]))
    assert items == [1, 2, 3]
    assert [record.getMessage() for record in caplog.records] == [
        "fits: 3 to do",
        "fits: 1 of 3 (a) done, 20 s spent, about 40 s left",
        "fits: 2 of 3 (b) done, 60 s spent, about 30 s left",
        "fits: 3 of 3 (c) done, 2 min spent, about 0 s left",
    ]
