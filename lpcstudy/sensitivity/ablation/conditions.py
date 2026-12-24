"""Remove each condition from the profile, and share the skill between them."""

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
    """Compute rows (b1) and (b2) for one profile: leave-one-out and Shapley.

    The targets, domains and regressor are those of
    :func:`lpcstudy.hypotheses.noise_redundancy.qn_profile_block`
    (``qn_targets``, ``qn_regressor(seed)``). For each target, a model is
    fitted on each non-empty subset ``S`` of the four coordinates, on the
    training rows of the domain of the target. It is scored on the test rows of
    that domain. The empty subset is the training-mean predictor. With ``F``
    the full set:

    * (b1) ``Delta R^2_X = R^2(F) - R^2(F without X)``. For ``X = N`` this is
      the Q-N statistic, with the same operations. Thus, with the same
      ``boot_seed`` and level, its output values equal those of Q-N bit for
      bit.
    * (b2) ``phi_X = sum_{S not containing X} |S|! (3 - |S|)! / 4!
      [R^2(S + X) - R^2(S)]``. The sum over ``X`` is ``R^2(F) - R^2(empty)``.

    Notes
    -----
    All rows of the three targets are one vector statistic, so they share
    the resamples. These are the Q-N resamples when ``boot_seed`` is the
    generator of Q-N. The models stay fixed in the resamples. The interior
    filter applies in each resample, as in Q-N. A resample with a value
    that is not finite fails and is counted. The Q-N table
    (``noise_redundancy.qn_reading``) reads each interval, also for the horizon
    target (draft section 7.2).

    Parameters
    ----------
    x_train, x_test, w_train, w_test, log_t_train, log_t_test
        As in :func:`lpcstudy.hypotheses.noise_redundancy.qn_profile_block`.
    seed : int
        Master seed for
        :func:`lpcstudy.hypotheses.noise_redundancy.qn_regressor`.
    n_resamples, block : int
        Number of bootstrap resamples, and block length in states.
    boot_seed : int or np.random.Generator
        Source of randomness for the resample indices.
    level : float, optional
        Interval level (dimensionless), by default ``PROFILE_LEVEL``.
    horizon_cap : float, optional
        Censoring value of the log horizon, ``ln H_max``. If given, each
        row of ``log_horizon`` gets ``n_censored``, the test states with
        ``log_t >= horizon_cap`` (``T >= 8`` Lyapunov times), and
        ``n_uncensored``. A horizon row with fewer than 50 uncensored test
        states reads "undetermined", with the reason ``n_uncensored < 50``.

    Returns
    -------
    dict
        For each target:

        * ``r2_by_subset``: the 16 point values.
        * ``leave_one_out`` and ``shapley``: for each condition, the point
          value, ``ci``, ``n_failed_resamples``, ``reading`` and
          ``reason``. Leave-one-out rows also have ``r2_without``.
        * ``shapley_sum``, ``r2_full_minus_empty``, ``n_train``, ``n_test``.
        * With ``horizon_cap``, the horizon target also has ``n_censored``
          and ``n_uncensored``, in the entry and in each row.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    preds = {
        name: _subset_predictions(x_train, x_test, rows, y, seed)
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
        n_test = int(rows_test.sum())
        censoring: dict[str, int] = {}
        if name == "log_horizon" and horizon_cap is not None:
            n_censored = int(np.sum(log_t_test[rows_test] >= horizon_cap))
            censoring = {
                "n_censored": n_censored,
                "n_uncensored": n_test - n_censored,
            }
        columns = slice(t * n_rows, (t + 1) * n_rows)
        out[name] = {
            **_ablation_entry(
                r2_all(name, np.flatnonzero(rows_test)),
                point[columns],
                values[:, columns],
                level,
                n_test,
                censoring,
            ),
            "n_train": int(rows_train.sum()),
            "n_test": n_test,
            **censoring,
        }
    return out


def _subset_predictions(
    x_train: np.ndarray,
    x_test: np.ndarray,
    rows: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> dict[tuple[int, ...], np.ndarray]:
    """Fit one target on every condition subset and predict the test states.

    The empty subset is the training-mean predictor.
    """
    preds = {(): np.full(len(x_test), y[rows].mean())}
    for subset in SUBSETS[1:]:
        preds[subset] = (
            qn_regressor(seed)
            .fit(_columns(x_train[rows], subset), y[rows])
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


def _ablation_entry(
    r2: dict[tuple[int, ...], float],
    point: np.ndarray,
    values: np.ndarray,
    level: float,
    n_test: int,
    censoring: dict[str, int],
) -> dict:
    """Return the rows of one target from its eight statistics.

    ``point`` and the columns of ``values`` follow ``_condition_shares``.
    """
    full, n_conditions = SUBSETS[-1], len(CONDITIONS)
    rows = []
    for column in values.T:
        lower, upper, n_failed = percentile_interval(column, level)
        reading, reason = qn_reading_reason(lower, upper, n_test)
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

    Parameters
    ----------
    core : Cell
        Core cell.
    rules : FittedRules
        Rules fitted on the core cell.
    config : StudyConfig
        Study configuration.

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
