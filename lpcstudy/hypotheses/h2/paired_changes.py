"""Compare the same states in two cells of the study."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.verdicts import criterion_verdict


def per_state_spearman_counted(
    levels: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return the Spearman correlation of each row of ``values`` and ``levels``.

    Ties, for example weights clipped to 0 at several levels, get average
    ranks. Thus a state with the same weight at each level scores 0, not +1.
    This 0 is the convention that defines the H2b part (i) estimand. It moves
    the mean toward 0 and cannot change its sign. The states with this score
    have a zero rank denominator, and the function returns their count.

    The count is of ``not (denom > 0)``, which also includes a NaN
    denominator. ``rankdata`` propagates NaN, so ``np.where`` scores 0 for a
    row with a non-finite weight, and the count must include it. With
    ``denom == 0``, such a row would score 0 without a count. Such a row
    cannot occur now. The weights are ``oracle_weight`` of moments from errors
    clipped at +-10, so they are finite. :func:`h2b_knob_response` uses them
    without a change.

    Parameters
    ----------
    levels : np.ndarray
        The levels, shape ``(L,)``.
    values : np.ndarray
        Values of each state at each level, shape ``(n, L)``.

    Returns
    -------
    tuple[np.ndarray, int]
        The correlation of each state, and the number of states that score 0
        by the convention.
    """
    ranks = rankdata(values, axis=1)
    lev = rankdata(levels)
    lev_c = lev - lev.mean()
    ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(ranks_c**2, axis=1) * np.sum(lev_c**2))
    return (
        np.where(denom > 0, ranks_c @ lev_c / np.maximum(denom, 1e-300), 0.0),
        int((~(denom > 0)).sum()),
    )


def split_weights(cell: Cell, config: StudyConfig) -> np.ndarray:
    """Return the oracle weights ``w*(H_ref)`` of the test-sweep states."""
    m = cell.splits["test"].moments
    return oracle_weight(m)[:, m.at(config.reference_horizon)]


def missing_cells(cells: dict, wanted: list[tuple[float, int]]) -> list[str]:
    """Return the names of the cells in ``wanted`` that are not in ``cells``."""
    return [
        f"rho={rho:g} n_lib={n}" for rho, n in wanted if (rho, n) not in cells
    ]


def paired_change(
    low: np.ndarray,
    high: np.ndarray,
    config: StudyConfig,
    level: float,
    labels: tuple[str, ...],
    name: str,
    statistic: str = "mean",
    mc_error: bool = False,
) -> tuple[dict, str, str | None]:
    """Return the bootstrap interval of a mean or median of paired differences.

    Each state has a value in a ``low`` cell and in a ``high`` cell, for
    example the weight at two library sizes. Thus the difference of each state
    is *paired*. One index array, the block resample of the states, serves
    both cells. The generator is ``make_rng(config.seed, *labels)``, and the
    labels of the callers start with the system. The failure rule applies.
    If ``mc_error`` is True, the result also has ``ci_mc_se``, from
    ``intervals.endpoint_mc_error`` on the same resample values. Only the
    primary H2b part (ii) sets it. The estimate and the interval are those of
    ``block_bootstrap_counted``. This function calls its body
    (``bootstrap_values``, then ``percentile_interval``), bit for bit the same.

    Parameters
    ----------
    low, high : np.ndarray
        Values of each state in the two cells, shape ``(n,)``.
    config, level, labels, name, statistic, mc_error
        Study configuration, confidence level, generator labels, result key,
        ``"mean"`` or ``"median"``, and the flag for ``ci_mc_se``.

    Returns
    -------
    tuple[dict, str, str | None]
        ``{<name>, ci, level, n_states, n_failed_resamples,
        n_zero_difference}``, plus ``ci_mc_se`` if ``mc_error`` is True. Then
        the verdict and the reason of the criterion "lower bound > 0" (strict)
        from ``criterion_verdict``.

    Raises
    ------
    ValueError
        If ``low`` and ``high`` are not 1-D arrays of the same shape.
    """
    if low.shape != high.shape or low.ndim != 1:
        raise ValueError(
            "paired cells must hold the same states; "
            f"got {low.shape}, {high.shape}"
        )
    diff = high - low
    center = np.mean if statistic == "mean" else np.median
    point, values = bootstrap_values(
        lambda idx: float(center(diff[idx])),
        len(diff),
        config.bootstrap_resamples,
        config.bootstrap_block,
        make_rng(config.seed, *labels),
    )
    lower, upper, n_failed = percentile_interval(values, level)
    verdict, reason = criterion_verdict(
        float(point),
        lower,
        upper,
        (0.0, np.inf),
        (False, True),
        n_states=len(diff),
    )
    out = {
        name: float(point),
        "ci": [lower, upper],
        "level": level,
        "n_states": int(len(diff)),
        "n_failed_resamples": n_failed,
        "n_zero_difference": int(np.count_nonzero(diff == 0.0)),
    }
    if mc_error:
        out["ci_mc_se"] = list(endpoint_mc_error(values, level))
    return out, verdict, reason


def unavailable(
    level: float, missing: list[str], name: str
) -> tuple[dict, str, str]:
    """Return a paired change that cannot be computed: no value, inconclusive.

    A missing cell gives None entries, not NaN, and a reason that names the
    cells. No value is invented.

    Parameters
    ----------
    level : float
        Confidence level (dimensionless).
    missing : list[str]
        Names of the missing cells.
    name : str
        Key of the statistic.

    Returns
    -------
    tuple[dict, str, str]
        The result, "inconclusive" and the reason.
    """
    return (
        {
            name: None,
            "ci": None,
            "level": level,
            "n_states": None,
            "n_failed_resamples": None,
            "n_zero_difference": None,
        },
        "inconclusive",
        "missing cell(s): " + ", ".join(missing),
    )
