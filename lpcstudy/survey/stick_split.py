"""Say which swinging-stick clips are reserved for the later test."""

from __future__ import annotations

from lpc.randomness import make_rng

CLIPS = 85
"""Clips in the published data set, numbered from 0."""

RESERVED = 28


def reserved_clips() -> frozenset[int]:
    """Return the clip numbers that are reserved.

    They are one block of neighbors, a third of the clips. Neighbors can
    come from the same video, so scattered clips would not be independent.
    """
    rng = make_rng(20261225, "swinging-stick", "reserved-clips")
    first = int(rng.integers(CLIPS - RESERVED + 1))
    return frozenset(range(first, first + RESERVED))


def refuse_reserved_clip(clip: int) -> None:
    """Raise PermissionError if a clip is reserved."""
    if clip in reserved_clips():
        raise PermissionError(f"swinging-stick clip {clip} is reserved")
