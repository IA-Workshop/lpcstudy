"""Report the progress of a long run through the log."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator, Sequence
from typing import TypeVar

Item = TypeVar("Item")

LOG = logging.getLogger("lpcstudy")


def follow(
    items: Sequence[Item], label: str, names: Sequence[str] | None = None
) -> Iterator[Item]:
    """Yield the items, and log a line before the first and after each one.

    Each line gives the time since the start and an estimate of the time that
    is left, from the mean time of the finished items. The first item often
    includes the compilation, so the early estimates are too long.

    Parameters
    ----------
    items : Sequence
        The items of a loop.
    label : str
        What the loop does.
    names : Sequence[str], optional
        Name of each item for the log.
    """
    total, start = len(items), time.perf_counter()
    LOG.info("%s: %d to do", label, total)
    for k, item in enumerate(items, 1):
        yield item
        spent = time.perf_counter() - start
        name = f" ({names[k - 1]})" if names else ""
        left = spent / k * (total - k)
        LOG.info(
            "%s: %d of %d%s done, %s spent, about %s left",
            label,
            k,
            total,
            name,
            show_time(spent),
            show_time(left),
        )


def show_time(seconds: float) -> str:
    """Return a time in seconds, or in minutes from two minutes on."""
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def show_progress() -> None:
    """Send the log to the error stream, with the time of day."""
    logging.basicConfig(
        stream=sys.stderr, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    LOG.setLevel(logging.INFO)
