"""Remove each condition from the profile, and share the skill between them.

The four conditions R, O, I and N are the coordinates of the profile. The
procedure is that of the estimate Q-N, "how much does N add to the other
three?" (v3, section 2), in ``noise_redundancy.qn_profile_block``. A model is
fitted on each subset ``S`` of the conditions, with the set ``F`` of all
four. The empty subset is the training-mean predictor.

* Row (b1), leave one out: ``Delta R^2_X = R^2(F) - R^2(F without X)``. For
  ``X = N`` this is the statistic of Q-N.
* Row (b2), the Shapley share: ``phi_X = sum_{S not containing X}
  |S|! (3 - |S|)! / 4! [R^2(S + X) - R^2(S)]``. The sum over ``X`` is
  ``R^2(F) - R^2(empty)``.

The models stay fixed in the bootstrap resamples. All rows of the three
targets share the resamples.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.noise_redundancy import (
    QN_PROFILES,
    qn_data,
    qn_reading_reason,
    qn_regressor,
    qn_targets,
    r_squared,
)
from lpcstudy.records import Cell, FittedRules
from lpcstudy.sensitivity.ablation.readings import PROFILE_LEVEL, finite_or_none
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.intervals import percentile_interval
from lpcstudy.statistics.verdicts import MIN_STATES

CONDITIONS: tuple[str, ...] = ("R", "O", "I", "N")
"""Four profile coordinates, in the column order of the profile."""
EMPTY_SUBSET: str = "none"
"""Key of the empty subset (the training-mean predictor) in ``r2_by_subset``."""


def subset_key(columns: tuple[int, ...]) -> str:
    """Return the key of a subset of conditions: its letters, or ``none``."""
    return "".join(CONDITIONS[j] for j in columns) or EMPTY_SUBSET


def shapley_weight(size: int, n_players: int = len(CONDITIONS)) -> float:
    """Return the Shapley weight ``|S|! (p - 1 - |S|)! / p!`` of a subset.

    Here ``|S|`` is ``size`` and ``p`` is ``n_players``.
    """
    return (
        factorial(size) * factorial(n_players - 1 - size) / factorial(n_players)
    )


SUBSETS: tuple[tuple[int, ...], ...] = tuple(
    s
    for size in range(len(CONDITIONS) + 1)
    for s in combinations(range(len(CONDITIONS)), size)
)
"""Sixteen subsets of the four conditions, by size, each in column order."""


def _columns(profile: np.ndarray, subset: tuple[int, ...]) -> np.ndarray:
    """Return the columns ``subset`` of ``profile``, indexed as Q-N indexes.

    Q-N fits the full model on the profile itself, and the model of three
    coordinates on the slice ``[:, :3]``. Thus a leading run of columns is
    a slice, the same array operation. Any other subset is a list index.
    """
    if subset == tuple(range(profile.shape[1])):
        return profile
    if subset == tuple(range(len(subset))):
        return profile[:, : len(subset)]
    return profile[:, list(subset)]


def profile_ablation_block(
    x_train: np.ndarray,
    x_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
    log_t_train: np.ndarray,
    log_t_test: np.ndarray,
    *,
    seed: int,
    n_resamples: int,
    block: int,
    boot_seed: int | np.random.Generator,
    level: float = PROFILE_LEVEL,
    horizon_cap: float | None = None,
) -> dict:
    """Compute rows (b1) and (b2) for one profile, for each target of Q-N.

    The arrays, targets and domains are those of
    ``noise_redundancy.qn_profile_block``. The interior filter applies in
    each resample. With the ``boot_seed`` and level of Q-N, the rows of N
    equal Q-N bit for bit. ``seed`` is for ``qn_regressor``. ``block`` is in
    states.

    ``horizon_cap`` is the censoring value of the log horizon, ``ln H_max``.
    With it, the rows of ``log_horizon`` also count the test states with
    ``log_t >= horizon_cap``. A horizon row with fewer than 50 uncensored
    states reads "undetermined".

    Returns
    -------
    dict
        For each target, the entry of ``_target_entry``, with ``n_train``
        and ``n_test``.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    preds = {
        name: _subset_predictions((x_train[rows], y[rows]), x_test, seed)
        for name, (rows, y, _, _) in targets.items()
    }

    def r2_all(name: str, idx: np.ndarray) -> dict[tuple[int, ...], float]:
        """Return the R^2 of each subset for target ``name`` on ``idx``."""
        return {
            s: r_squared(targets[name][3], preds[name][s], idx) for s in SUBSETS
        }

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return all rows of all targets on the resample ``idx``."""
        out = []
        for name, (_, _, rows_test, _) in targets.items():
            out += _condition_shares(r2_all(name, idx[rows_test[idx]]))
        return np.array(out)

    point, values = bootstrap_values(
        stat, len(w_test), n_resamples, block, boot_seed
    )
    n_rows = 2 * len(CONDITIONS)
    out: dict = {}
    for t, (name, (rows_train, _, rows_test, _)) in enumerate(targets.items()):
        counts = {"n_test": int(rows_test.sum())}
        if name == "log_horizon" and horizon_cap is not None:
            counts |= _censoring(log_t_test[rows_test], horizon_cap)
        columns = slice(t * n_rows, (t + 1) * n_rows)
        out[name] = {
            **_target_entry(
                r2_all(name, np.flatnonzero(rows_test)),
                point[columns],
                _interval_rows(values[:, columns], level, counts),
            ),
            "n_train": int(rows_train.sum()),
            **counts,
        }
    return out


def _censoring(log_t: np.ndarray, horizon_cap: float) -> dict[str, int]:
    """Count the test states with a censored log horizon, and the others."""
    n_censored = int(np.sum(log_t >= horizon_cap))
    return {
        "n_censored": n_censored,
        "n_uncensored": len(log_t) - n_censored,
    }


def _subset_predictions(
    train: tuple[np.ndarray, np.ndarray], x_test: np.ndarray, seed: int
) -> dict[tuple[int, ...], np.ndarray]:
    """Fit one target on each subset of conditions, and predict the test.

    ``train`` holds the profile and the target of the training rows. The
    empty subset is the training-mean predictor.
    """
    x, y = train
    preds = {(): np.full(len(x_test), y.mean())}
    for subset in SUBSETS[1:]:
        preds[subset] = (
            qn_regressor(seed)
            .fit(_columns(x, subset), y)
            .predict(_columns(x_test, subset))
        )
    return preds


def _without(subset: tuple[int, ...], j: int) -> tuple[int, ...]:
    """Return the subset without the condition ``j``."""
    return tuple(k for k in subset if k != j)


def _condition_shares(r2: dict[tuple[int, ...], float]) -> list[float]:
    """Return the leave-one-out losses, then the Shapley shares, of R^2."""
    full = SUBSETS[-1]
    loo = [r2[full] - r2[_without(full, j)] for j in range(len(CONDITIONS))]
    phi = [
        sum(
            shapley_weight(len(s)) * (r2[tuple(sorted((*s, j)))] - r2[s])
            for s in SUBSETS
            if j not in s
        )
        for j in range(len(CONDITIONS))
    ]
    return loo + phi


def _interval_rows(
    values: np.ndarray, level: float, counts: dict[str, int]
) -> list[dict]:
    """Return the interval and the reading of each statistic of one target.

    Each column of ``values`` has the resamples of one statistic. A resample
    with a value that is not finite fails and is counted. The Q-N table
    (``noise_redundancy.qn_reading``) reads each interval, also for the
    horizon target (draft section 7.2). ``counts`` has ``n_test``, and the
    two censoring counts for a horizon row.
    """
    censoring = {k: v for k, v in counts.items() if k != "n_test"}
    rows = []
    for column in values.T:
        lower, upper, n_failed = percentile_interval(column, level)
        reading, reason = qn_reading_reason(lower, upper, counts["n_test"])
        if censoring and censoring["n_uncensored"] < MIN_STATES:
            reading = "undetermined"
            reason = f"n_uncensored < {MIN_STATES}"
        rows.append(
            {
                "ci": [lower, upper],
                "n_failed_resamples": n_failed,
                "reading": reading,
                "reason": reason,
                **censoring,
            }
        )
    return rows


def _target_entry(
    r2: dict[tuple[int, ...], float], point: np.ndarray, rows: list[dict]
) -> dict:
    """Return the two rows of each condition for one target.

    ``r2`` has the 16 point values. ``point`` and ``rows`` have the eight
    statistics and their intervals, in the order of ``_condition_shares``.
    """
    full, n_conditions = SUBSETS[-1], len(CONDITIONS)
    return {
        "r2_by_subset": {subset_key(s): finite_or_none(r2[s]) for s in SUBSETS},
        "leave_one_out": {
            name: {
                "delta_r2": float(point[j]),
                "r2_without": finite_or_none(r2[_without(full, j)]),
                **rows[j],
            }
            for j, name in enumerate(CONDITIONS)
        },
        "shapley": {
            name: {
                "share": float(point[n_conditions + j]),
                **rows[n_conditions + j],
            }
            for j, name in enumerate(CONDITIONS)
        },
        "shapley_sum": float(np.sum(point[n_conditions:])),
        "r2_full_minus_empty": float(r2[full] - r2[()]),
    }


def profile_ablation(
    core: Cell, rules: FittedRules, config: StudyConfig
) -> dict:
    """Compute rows (b1) and (b2) for the oracle and deployable profiles.

    The oracle profile is primary. The data are those of Q-N
    (``noise_redundancy.qn_data``). Each profile gets a new Q-N generator,
    ``make_rng(config.seed, system, "bootstrap", "Q-N")``, so the resamples
    are those of Q-N. This sharing is intentional: the row that drops N is
    Q-N.

    Returns
    -------
    dict
        ``role``, ``primary``, ``level``, one block of
        :func:`profile_ablation_block` for each profile, and ``threshold``.
    """
    data = qn_data(core, rules, config)
    out: dict = {
        "role": "estimate",
        "primary": "oracle",
        "level": PROFILE_LEVEL,
    }
    for kind in QN_PROFILES:
        x_train, x_test = data[kind]
        out[kind] = profile_ablation_block(
            x_train,
            x_test,
            data["w_train"],
            data["w_test"],
            data["log_t_train"],
            data["log_t_test"],
            seed=config.seed,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            boot_seed=make_rng(config.seed, core.system, "bootstrap", "Q-N"),
            level=PROFILE_LEVEL,
            horizon_cap=float(np.log(config.horizon_max)),
        )
    out["threshold"] = (
        "estimate, no pass/fail: leave-one-out Delta R^2_X and Shapley share "
        "phi_X (16 subsets, empty = training mean) by the Q-N procedure; each "
        "interval read by the Q-N table of v3 section 7"
    )
    return out
