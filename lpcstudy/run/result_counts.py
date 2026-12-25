"""Copy the counts that the hypothesis results already hold."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

RESULT_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "degenerate_fits",
        "n_caught_exceptions",
        "n_covariance_warnings",
        "n_constant_states",
        "n_degenerate_pairs",
        "n_dropped_resamples",
        "n_empty_regimes",
        "n_excluded_nonfinite",
        "n_excluded_states",
        "n_exponent_at_bound",
        "n_failed_resamples",
        "n_floored",
        "n_floored_2L",
        "n_ineligible_states",
        "n_km_not_reached",
        "n_nonfinite",
        "n_screened_out",
        "n_zero_difference",
        "nan_resamples",
        "range_n_failed_resamples",
        "zero_variance_corr",
    }
)
"""Result keys that count excluded, failed, replaced, dropped or constant cases.

The walker :func:`collect_result_counts` copies each integer below such a
key into ``handling.result_counts``. The result key stays the reference.
Some keys need a note:

* ``n_zero_difference``: the states with a paired change of exactly 0. In
  H2e this follows from the zero-variance convention: a state with zero
  variance in both cells has a difference of 0.
* ``n_floored_2L``: the H1b floor under the clip perturbation.
* ``n_caught_exceptions``: the exceptions that the clip-sensitivity block
  catches and records.

The set leaves out ``n_states`` (a size) and ``n_noncontiguous_states`` (a
property of the H2a(i) statistic).
"""


UNCOUNTED_LEAF_KEYS: frozenset[str] = frozenset({"n_states"})
"""Integer leaves below a counted key that are sizes, not handled cases.

The walker skips them. For example,
``H2e.zero_variance_corr.<rho>.<n_lib>.n_states`` is a denominator, and it
is always nonzero.
"""


def collect_result_counts(result: object, path: str = "") -> dict[str, int]:
    """Copy the integer counts below each key of ``RESULT_COUNT_KEYS``.

    The function goes down through the dicts and lists of ``result``, and
    does not change them. Below a counted key, it records each ``int`` that
    is not a ``bool`` under its path. The path joins the keys with ``/``,
    because keys such as ``0.01`` contain dots. ``path`` is the prefix of
    each path. The function skips the other values and each key in
    ``UNCOUNTED_LEAF_KEYS``.
    """
    return dict(_find_counts(result, path))


def _find_counts(node: object, path: str) -> Iterator[tuple[str, int]]:
    """Find the counted keys below ``node``, and yield each path and count."""
    for key, value in _children(node):
        child = f"{path}/{key}" if path else str(key)
        read = _read_counts if key in RESULT_COUNT_KEYS else _find_counts
        yield from read(value, child)


def _read_counts(node: object, path: str) -> Iterator[tuple[str, int]]:
    """Yield the path and the value of each integer at or below ``node``."""
    if isinstance(node, (int, np.integer)) and not isinstance(node, bool):
        yield path, int(node)
    for key, value in _children(node):
        if key not in UNCOUNTED_LEAF_KEYS:
            yield from _read_counts(value, f"{path}/{key}")


def _children(node: object) -> Iterable[tuple[object, object]]:
    """Return the ``(key, value)`` pairs of a dict or a list, else nothing."""
    if isinstance(node, dict):
        return node.items()
    return enumerate(node) if isinstance(node, list) else ()
