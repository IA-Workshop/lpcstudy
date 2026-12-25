"""Name the starting guesses that the state fit tries for a system."""

from __future__ import annotations

ESTIMATOR_STARTS: tuple[str, ...] = ("network", "pair", "continuation")
"""Known starts of the Levenberg-Marquardt (LM) refinement of the estimator.

* ``network``: the network estimate of the window-start state.
* ``pair``: the whitened window-start state of the estimator training pair
  whose noise-free delay vector is nearest to the noisy input.
* ``continuation``: the network start refined on the ``m + 1`` oldest delay
  coordinates, then on one more coordinate at each stage.

The fit runs from each start and keeps the lowest final cost.
"""

SINGLE_START: tuple[str, ...] = ("network",)
"""Default starts: the network start only."""


def check_starts(starts: tuple[str, ...]) -> tuple[str, ...]:
    """Make sure that a tuple of estimator starts is valid, and return it.

    Parameters
    ----------
    starts : tuple[str, ...]
        Names from ``ESTIMATOR_STARTS``. The first name is ``"network"``,
        because the first start wins ties. No name occurs twice.

    Returns
    -------
    tuple[str, ...]
        ``starts`` unchanged.

    Raises
    ------
    ValueError
        If ``starts`` is not a tuple, is empty, does not begin with
        ``"network"``, repeats a name or holds an unknown name.
    """
    if not isinstance(starts, tuple) or not starts:
        raise ValueError(f"starts must be a non-empty tuple, got {starts!r}")
    unknown = [name for name in starts if name not in ESTIMATOR_STARTS]
    if unknown:
        raise ValueError(
            f"unknown estimator starts {unknown}; known: {ESTIMATOR_STARTS}"
        )
    if starts[0] != "network":
        raise ValueError(f"the first start must be 'network', got {starts!r}")
    if len(set(starts)) != len(starts):
        raise ValueError(f"estimator starts repeat a name: {starts!r}")
    return starts
