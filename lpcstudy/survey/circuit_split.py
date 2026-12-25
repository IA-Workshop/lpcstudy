"""Say which circuit recordings are reserved for the later test."""

from __future__ import annotations

from lpc.randomness import make_rng

RUNS = 161
"""Recordings of one board, numbered from 1."""

RESERVED_BOARD = 4


def reserved_runs() -> frozenset[int]:
    """Return the run numbers that are reserved on boards 1 to 3.

    They are a random third of the numbers, the same on each board.
    """
    rng = make_rng(20261225, "circuit", "reserved-runs")
    chosen = rng.choice(RUNS, size=RUNS // 3, replace=False) + 1
    return frozenset(int(run) for run in chosen)


def refuse_reserved(board: int, run: int) -> None:
    """Raise PermissionError if a recording is reserved."""
    if board == RESERVED_BOARD or run in reserved_runs():
        raise PermissionError(f"board {board}, run {run} is reserved")
