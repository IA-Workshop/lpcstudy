"""Say which filmed pendulum launches are reserved for the later test."""

from __future__ import annotations

from lpc.randomness import make_rng

LAUNCHES = 21
"""Launches of the IBM double pendulum, numbered from 0."""


def reserved_launches() -> frozenset[int]:
    """Return the launch numbers that are reserved: a random third."""
    rng = make_rng(20261225, "pendulum", "reserved-launches")
    chosen = rng.choice(LAUNCHES, size=LAUNCHES // 3, replace=False)
    return frozenset(int(launch) for launch in chosen)


def refuse_reserved(launch: int) -> None:
    """Raise PermissionError if a launch is reserved."""
    if launch in reserved_launches():
        raise PermissionError(f"launch {launch} is reserved")
