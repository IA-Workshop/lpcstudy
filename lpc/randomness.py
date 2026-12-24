"""Make every random number from one master seed and a label."""

from __future__ import annotations

import zlib

import numpy as np


def make_rng(seed: int, *keys: object) -> np.random.Generator:
    """Make a repeatable random generator for one purpose.

    The same ``seed`` and labels always give the same stream. Different
    labels give independent streams. Thus a new random step in one place
    cannot change the numbers of a different place.

    Parameters
    ----------
    seed : int
        The master seed.
    *keys : object
        Labels (system, split, purpose, ...). The function joins them with
        "|" and adds their CRC-32 checksum to the seed.

    Returns
    -------
    np.random.Generator
        An independent generator for that purpose.
    """
    label = "|".join(str(k) for k in keys).encode()
    return np.random.default_rng([seed, zlib.crc32(label)])


SKLEARN_SEED_LIMIT: int = 2**32
"""Upper limit (not included) of a scikit-learn ``random_state``.

scikit-learn accepts ``random_state`` only in ``[0, 2**32 - 1]``."""


def sklearn_seed(seed: int, label: str) -> int:
    """Make a seed that scikit-learn accepts for ``random_state=``.

    The scikit-learn function ``check_random_state`` raises ``ValueError``
    for a seed of ``2**32`` or more. The registered seeds DEV-1 to DEV-4 and
    each 62-bit confirmatory seed are above this limit. The function returns
    a seed in the range without change, so the streams of seeds below
    ``2**32`` (DEV-0) do not change. For other seeds, it makes a 32-bit value
    from ``make_rng(seed, "sklearn", label)``. See DEC-0008 B (scikit-learn
    seeds) in docs/agent/records/decisions.md.

    Parameters
    ----------
    seed : int
        The master seed (``config.seed``).
    label : str
        The purpose of the estimator. Use a different label at each
        ``random_state=`` site.

    Returns
    -------
    int
        ``seed`` if ``0 <= seed < 2**32``, else an integer in ``[0, 2**32)``
        that is a deterministic function of ``(seed, label)``.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is negative.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if seed < SKLEARN_SEED_LIMIT:
        return int(seed)
    return int(
        make_rng(int(seed), "sklearn", label).integers(0, SKLEARN_SEED_LIMIT)
    )
