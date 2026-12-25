"""Compare the same states in two cells of the study."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from lpc.blend.weight import oracle_weight
from lpc.floors import TINY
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

    Ties, for example weights clipped to 0, get average ranks. A state with the
    same weight at each level scores 0, not +1. This convention defines the
    estimand of H2b part (i). It moves the mean toward 0 and cannot change its
    sign.

    Parameters
    ----------
    levels : np.ndarray
        The levels, shape ``(L,)``.
    values : np.ndarray
        Values of each state at each level, shape ``(n, L)``.

    Returns
    -------
    tuple[np.ndarray, int]
        The correlations, and the number of states that score 0 this way.
    """
    ranks = rankdata(values, axis=1)
    lev = rankdata(levels)
    lev_c = lev - lev.mean()
    ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
    # ``not (denom > 0)`` also counts a NaN, which rankdata gives for a row with
    # a non-finite weight. The weights are finite now, so there is none.
    denom = np.sqrt(np.sum(ranks_c**2, axis=1) * np.sum(lev_c**2))
    return (
        np.where(denom > 0, ranks_c @ lev_c / np.maximum(denom, TINY), 0.0),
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

    Each state has a value in a ``low`` and in a ``high`` cell, for example the
    weight at two library sizes. One resample of the states serves both cells.
    The criterion is "lower bound > 0" (strict).

    Parameters
    ----------
    low, high : np.ndarray
        Values of each state in the two cells, shape ``(n,)``.
    labels, name : tuple[str, ...], str
        Labels of the generator, with the system first, and the result key.
    statistic, mc_error : str, bool
        ``"mean"`` or ``"median"``, and if the result has ``ci_mc_se``.

    Returns
    -------
    tuple[dict, str, str | None]
        The result, the verdict and its reason.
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

    The entries are None, not NaN. The arguments are the confidence level, the
    names of the missing cells and the key of the statistic. The reason names
    the cells.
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
