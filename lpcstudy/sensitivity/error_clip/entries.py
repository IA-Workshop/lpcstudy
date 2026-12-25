"""Record how far the doubled clip moves one number.

Let ``T`` be the estimate that decides a verdict, and ``T2`` the same under
the doubled clip. An entry holds the change ``T2 - T``, its ratio to the
half-width of the interval, and a flag. Each verdict is in one of four
*tiers*:

* A, exact recomputation: H1b (PLP), H2a(ii), H2b, H2c, H2d and H3c.
* B, a bound from counts: H2e, the median of the differences per state.
* C, a count of the affected states: Q-N and H3b.
* D, invariant by an argument that the code checks at run time: H1c, H2a(i)
  and H3a (see ``invariance``).

A quantity that the code cannot compute has ``status = "not_computed"`` and
a ``reason``. It never has a False flag.
"""

from __future__ import annotations

import numpy as np

# The flag fires when ``FLAG_FACTOR * |delta| > hw`` (dimensionless). A
# shift below one tenth of the interval half-width is immaterial: a
# numerical error at least 10 times below the sampling half-width can be
# ignored (NVVUQ.9, "numerical error estimated", in
# docs/agent/governance/LVL1-profile-NVVUQ.md).
FLAG_FACTOR: float = 10.0


# The flag rule.
def flag_rule(
    delta: float, lower: float, upper: float, verdict: str, verdict_2l: str
) -> tuple[bool, float | None]:
    """Return the flag: ``10 |delta| > hw``, or a changed verdict.

    ``delta`` is the change of the estimate. The half-width is ``hw = (upper
    - lower) / 2`` for the reported interval. ``verdict_2l`` is the verdict
    under the doubled clip. The inequality is strict. The code writes it
    multiplied out, never as ``|delta| / hw > 0.1``, so the edge is exact in
    floating point. If ``hw`` is not finite, only the verdict clause applies.
    This occurs with failed resamples at the A3 tail. If ``hw = 0``, the
    first clause is ``delta != 0``.

    Returns
    -------
    tuple[bool, float | None]
        The flag, and the ratio ``|delta| / hw``. The ratio is None if
        ``hw`` is not finite or is 0.
    """
    half_width = (upper - lower) / 2.0
    usable = bool(np.isfinite(half_width))
    flag = bool(
        (usable and FLAG_FACTOR * abs(delta) > half_width)
        or verdict_2l != verdict
    )
    ratio = (
        float(abs(delta) / half_width) if usable and half_width > 0.0 else None
    )
    return flag, ratio


def not_computed(reason: str, n_clipped: int = 0, bound: bool = False) -> dict:
    """Return the entry of a quantity that the code cannot compute.

    The entry is visible in the results, and its flag is None, never False.

    Parameters
    ----------
    reason : str
        Why the code cannot compute the quantity.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the inputs.
    bound : bool
        True for a tier-B entry, with ``delta_bound`` and no ``verdict_2L``.

    Returns
    -------
    dict
        The entry, with ``status = "not_computed"``.
    """
    out = {
        "status": "not_computed",
        "reason": reason,
        "delta_bound" if bound else "delta": None,
        "ratio": None,
        "flag": None,
        "n_clipped_inputs": int(n_clipped),
    }
    if not bound:
        out["verdict_2L"] = None
    return out


def part_entry(
    estimate: float | None,
    interval: list | None,
    verdict: str,
    estimate_2l: float | None,
    interval_2l: list | None,
    verdict_2l: str,
    n_clipped: int,
) -> dict:
    """Return the clip-sensitivity entry of one part with a verdict (tier A).

    Parameters
    ----------
    estimate, interval, verdict
        ``T``, its interval and its verdict, as the verdict code gives them.
        The estimate and the interval are None if not computed.
    estimate_2l, interval_2l, verdict_2l
        The same under the doubled clip. The code only checks that
        ``interval_2l`` is not None.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the changed inputs of this
        part. The value 0 means that the doubled clip does not affect it.

    If ``T`` or ``T2`` is absent or not finite, the entry has the status
    "not_computed", with a ``reason`` and no flag.
    """
    if estimate is None or interval is None:
        return not_computed("the verdict itself is not computed", n_clipped)
    if not np.isfinite(estimate):
        return not_computed("estimate not finite", n_clipped)
    if (
        estimate_2l is None
        or interval_2l is None
        or not np.isfinite(estimate_2l)
    ):
        return not_computed("estimate at 20 sigma_x not finite", n_clipped)
    delta = float(estimate_2l) - float(estimate)
    flag, ratio = flag_rule(
        delta, interval[0], interval[1], verdict, verdict_2l
    )
    return {
        "status": "computed",
        "reason": None,
        "delta": delta,
        "ratio": ratio,
        "flag": flag,
        "verdict_2L": verdict_2l,
        "n_clipped_inputs": int(n_clipped),
    }


def median_bound(diffs: np.ndarray, n_changed: int) -> float:
    """Return the largest move of the median if ``n_changed`` values change.

    This is the tier-B bound of H2e. Let ``d(1) <= ... <= d(n)`` be the
    sorted values and ``a = n_changed``. If at most ``a`` values change, the
    median stays in ``[d(m+1-a), d(m+1+a)]`` for ``n = 2m + 1``, and in
    ``[(d(m-a) + d(m+1-a)) / 2, (d(m+a) + d(m+1+a)) / 2]`` for ``n = 2m``.
    The values are differences of correlations, so they are in ``[-2, 2]``.
    Thus ``d(j)`` is -2 for ``j < 1`` and +2 for ``j > n``. The result is
    the larger distance from the median to the two limits (dimensionless).

    Raises
    ------
    ValueError
        If ``diffs`` is empty or not finite, or ``n_changed`` is negative.
    """
    d = np.sort(np.asarray(diffs, dtype=float).ravel())
    if d.size == 0 or not np.all(np.isfinite(d)) or n_changed < 0:
        raise ValueError(
            "median_bound needs finite differences and n_changed >= 0"
        )
    n, a = d.size, int(n_changed)

    def at(
        j: int,
    ) -> float:
        """Return ``d(j)`` (1-based), or the range limit outside 1 to n."""
        return -2.0 if j < 1 else 2.0 if j > n else float(d[j - 1])

    m = n // 2
    if n % 2:
        median, lower, upper = float(d[m]), at(m + 1 - a), at(m + 1 + a)
    else:
        median = 0.5 * (float(d[m - 1]) + float(d[m]))
        lower = 0.5 * (at(m - a) + at(m + 1 - a))
        upper = 0.5 * (at(m + a) + at(m + 1 + a))
    return float(max(median - lower, upper - median))


def bound_entry(interval: list | None, bound: float, n_clipped: int) -> dict:
    """Return the clip-sensitivity entry of a tier-B quantity.

    The flag is ``10 * bound > hw``. It has no verdict clause, because the
    code does not recompute a verdict.

    Parameters
    ----------
    interval : list or None
        The reported interval ``[lo, hi]`` of the verdict.
    bound : float
        The bound on the change of the estimate, ``delta_bound``.
    n_clipped : int
        Number of clipped ``H_ref`` draws in the inputs.

    Returns
    -------
    dict
        The entry. If the half-width is not finite, the status is
        "not_computed".
    """
    half_width = (
        np.nan if interval is None else (interval[1] - interval[0]) / 2.0
    )
    if not np.isfinite(half_width):
        return not_computed(
            "interval half-width not finite (a bound has no second clause)",
            n_clipped,
            bound=True,
        )
    ratio = float(bound / half_width) if half_width > 0.0 else None
    return {
        "status": "computed",
        "reason": None,
        "delta_bound": float(bound),
        "ratio": ratio,
        "flag": bool(FLAG_FACTOR * bound > half_width),
        "n_clipped_inputs": int(n_clipped),
    }


def aggregate_flag(parts: dict[str, dict], extra: bool = False) -> bool | None:
    """Return the flag of a criterion with several parts.

    The flag is True if a part fired, or if ``extra`` is True. It is False if
    the code computed every part and no part fired. It is None if the code
    could not compute some part and no part fired.
    """
    flags = [p["flag"] for p in parts.values()]
    if extra or any(f is True for f in flags):
        return True
    return None if any(f is None for f in flags) else False


def hypothesis_entry(parts: dict[str, dict], **extra: object) -> dict:
    """Return ``{parts, flag, **extra}`` for one hypothesis.

    This function removes the key ``extra_flag`` from ``extra``. If its value
    is True, the flag fires.
    """
    fired = bool(extra.pop("extra_flag", False))
    return {"parts": parts, "flag": aggregate_flag(parts, fired), **extra}


# Recomputation of the tier-A verdict statistics.
def with_counts(entry: dict, n_failed: int | None, **more: int) -> dict:
    """Return ``entry`` plus the counts of the recomputation.

    Without these keys, the entry would drop the counts.

    Parameters
    ----------
    entry : dict
        A part entry. The function adds keys and changes no key.
    n_failed : int or None
        Number of failed bootstrap resamples of the recomputed statistic,
        as in the verdict code (*failure rule*: a resample fails if its value
        is not finite, and goes to the unfavorable tail). It is None if the
        recomputation gives no count. The key is ``n_failed_resamples``.
    **more : int
        Other counts, such as ``n_constant_states``.
    """

    return {
        **entry,
        "n_failed_resamples": None if n_failed is None else int(n_failed),
        **more,
    }


# Reading and logging.
def part_state(entry: dict) -> str:
    """Return the state of one entry: "none", "ok", "fired" or "not_computed".

    "none" means that no input is clipped. "ok" means that some input is
    clipped and the flag did not fire.
    """
    if entry["status"] != "computed":
        return "not_computed"
    if entry["flag"]:
        return "fired"
    return "none" if entry["n_clipped_inputs"] == 0 else "ok"
