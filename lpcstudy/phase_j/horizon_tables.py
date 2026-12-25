"""Make the tables of the horizon decision (experiments A and D)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lpcstudy.acceptance import SECONDARY_LEVEL
from lpcstudy.phase_j.context import Context, ProfileFits, setting_record
from lpcstudy.phase_j.estimates import (
    FULL,
    add_holm,
    difference_row,
    estimate_row,
    finite_or_none,
    interval_record,
    ratio_row,
    safe_ratio,
    shapley_rows,
)
from lpcstudy.phase_j.horizon_scores import (
    Crossing,
    comparable_pairs,
    concordance_matrix,
    coverage,
    interval_coverage,
    lyapunov_horizon,
    pinball,
    rearrange,
)
from lpcstudy.phase_j.jobs import TAUS, profile_inputs
from lpcstudy.phase_j.learner import FitResult
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    subset_key,
)


def horizon_block(
    ctx: Context, crossings: dict[str, Crossing], fits: ProfileFits
) -> tuple[dict, dict[str, np.ndarray]]:
    """Return the A and D results for the horizon decision on one profile.

    ``crossings`` has the crossings of the splits ``train`` and ``test``. The
    second item holds the pinball loss of each rule, for
    :func:`horizon_gap_block`.
    """
    data, index, test = ctx.data, ctx.index, crossings["test"]
    quantiles, counts = _rule_quantiles(data, crossings["train"], fits)
    pin = {k: pinball(test.y, q[..., 1], 0.5) for k, q in quantiles.items()}
    c_row = _concordance_rows(data, test, index)
    record = {
        "profile": fits.kind,
        "target": "Y = ln min(T_c, H_max), oracle hybrid at theta",
        "n_states": len(test.y),
        "n_censored": int((~test.event).sum()),
        "share_censored": float(np.mean(~test.event)),
        "rows": {
            name: {
                "pinball_0.5": float(pin[name].mean()),
                "c_index": c_row(q[..., 1]),
                **_coverage_rows(test, q, data.log_h_max),
                **counts[name],
            }
            for name, q in quantiles.items()
        },
        # Undefined form: T0 = inf, ties count 1/2.
        "lyapunov_rank": c_row(_lyapunov_times(data, fits.kind, "test")[0]),
        "drop_one": _horizon_drops(pin, index),
        "shapley_pinball": shapley_rows(
            {s: pin[subset_key(s)] for s in SUBSETS}, index
        ),
        "ladder": _horizon_ladder(pin, index),
    }
    return record, pin


def _rule_quantiles(
    data: SystemData, train: Crossing, fits: ProfileFits
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Return the quantiles ``(n, r, 3)`` of each rule, with counts.

    The rules are the fits, the constant ``none`` and the Lyapunov form.
    """
    quantiles, counts = _fitted_quantiles(fits.results, data.log_h_max)
    shape = (len(data.test["T"]), 1 if fits.kind == "oracle" else data.n_draws)
    quantiles["none"] = np.broadcast_to(
        np.quantile(train.y, TAUS), (*shape, len(TAUS))
    ).copy()
    counts["none"] = {"n_crossed": 0, "n_capped": 0, "fit": "closed form"}
    quantiles["lyapunov"], counts["lyapunov"] = _lyapunov_quantiles(
        data, fits.kind, train.y
    )
    return quantiles, counts


def _fitted_quantiles(
    results: dict[str, FitResult], cap: float
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Return the ordered, capped quantiles of every fit, with counts."""
    preds: dict[str, np.ndarray] = {}
    counts: dict[str, dict] = {}
    for name in sorted({k.split("/", 1)[1] for k in results}):
        fits = {tau: results[f"Q{tau:g}/{name}"] for tau in TAUS}
        ordered, crossed = rearrange(
            np.stack([fit.pred for fit in fits.values()], axis=-1)
        )
        preds[name] = np.minimum(ordered, cap)
        counts[name] = {
            "n_crossed": crossed,
            "n_capped": int(np.sum(ordered > cap)),
            "fit": {
                f"{tau:g}": setting_record(fit) for tau, fit in fits.items()
            },
        }
    return preds, counts


def _lyapunov_quantiles(
    data: SystemData, kind: str, y_train: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Return the quantiles of the Lyapunov-time rule (M-5), with counts.

    The rule has six constants and no fitted function of the profile: the
    residual quantiles where ``T0`` is defined, and the target quantiles where
    it is not.
    """
    t0_train, ok_train = _lyapunov_times(data, kind, "train")
    t0_test, ok_test = _lyapunov_times(data, kind, "test")
    y = np.broadcast_to(y_train[:, None], ok_train.shape)
    residual = np.quantile(y[ok_train] - np.log(t0_train[ok_train]), TAUS)
    undefined = np.quantile(y_train if ok_train.all() else y[~ok_train], TAUS)
    log_t0 = np.log(np.where(ok_test, t0_test, 1.0))[..., None]
    ordered, crossed = rearrange(
        np.where(ok_test[..., None], log_t0 + residual, undefined)
    )
    counts = {
        "n_crossed": crossed,
        "n_capped": int(np.sum(ordered > data.log_h_max)),
        "n_undefined_train": int((~ok_train).sum()),
        "n_undefined_test": int((~ok_test).sum()),
        "fit": "6 constants",
    }
    return np.minimum(ordered, data.log_h_max), counts


def _lyapunov_times(
    data: SystemData, kind: str, split: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``T0`` (steps) of a split, and the mask where it is defined."""
    return lyapunov_horizon(
        profile_inputs(data, kind, split),
        data.noise,
        data.theta,
        data.steps_per_lt,
    )


def _coverage_rows(test: Crossing, q: np.ndarray, cap: float) -> dict:
    """Return the coverage of each quantile and of the 80% interval."""
    return {
        "coverage": {
            f"{tau:g}": coverage(test.y, test.event, q[..., i], cap)
            for i, tau in enumerate(TAUS)
        },
        "coverage_80": interval_coverage(
            test.y, test.event, q[..., 0], q[..., 2], cap
        ),
    }


def _concordance_rows(
    data: SystemData, test: Crossing, index: np.ndarray
) -> Callable[[np.ndarray], dict]:
    """Return the function that gives the C-index row of a horizon score.

    The comparable pairs and their resampled totals are computed once, because
    every score shares them.
    """
    comparable = comparable_pairs(np.minimum(test.T_c, data.h_max), test.event)
    count_matrix = _count_matrix(index, len(test.y))
    totals = _resampled_totals(comparable.astype(float), count_matrix)
    n_pairs = comparable.sum()

    def c_row(score: np.ndarray) -> dict:
        """Return Harrell's C of a score, with its bootstrap interval."""
        k = concordance_matrix(score) * comparable
        point = float(k.sum() / n_pairs) if n_pairs else float("nan")
        values = safe_ratio(_resampled_totals(k, count_matrix), totals)
        row = {
            "c_index": finite_or_none(point),
            **interval_record(values, SECONDARY_LEVEL),
        }
        row.pop("ci_raw")
        return row

    return c_row


def _count_matrix(index: np.ndarray, n: int) -> np.ndarray:
    """Return how often each state occurs in each resample, ``(B, n)``."""
    out = np.zeros((len(index), n))
    rows = np.repeat(np.arange(len(index)), index.shape[1])
    np.add.at(out, (rows, index.ravel()), 1.0)
    return out


def _resampled_totals(
    pairs: np.ndarray, count_matrix: np.ndarray
) -> np.ndarray:
    """Return the total of a pair matrix ``(n, n)`` on each resample."""
    return np.einsum(
        "bi,ij,bj->b", count_matrix, pairs, count_matrix, optimize=True
    )


def _horizon_drops(
    pin: dict[str, np.ndarray], index: np.ndarray
) -> dict[str, dict]:
    """Return the loss of dropping each condition from the full model."""
    rivals = {
        name: subset_key(tuple(c for c in FULL if c != j))
        for j, name in enumerate(CONDITIONS)
    }
    return _pinball_rows(pin, rivals, index, 1.0 - 0.05 / len(CONDITIONS))


def _pinball_rows(
    pin: dict[str, np.ndarray],
    rivals: dict[str, str],
    index: np.ndarray,
    level: float,
) -> dict[str, dict]:
    """Compare the pinball loss of each rival with the full model's.

    ``rivals`` maps the name of a row to the key of its loss in ``pin``. The
    rows carry Holm-adjusted p values.
    """
    full = pin[subset_key(FULL)]
    rows = {
        name: {
            **difference_row(pin[key], full, index, level),
            "pinball_ratio": ratio_row(pin[key], full, index, level),
        }
        for name, key in rivals.items()
    }
    add_holm(rows)
    return rows


def _horizon_ladder(pin: dict[str, np.ndarray], index: np.ndarray) -> dict:
    """Return the ladder of horizon models, against the full one and below."""
    full_key = subset_key(FULL)
    order = ("none", "lyapunov", "RO", *CONDITIONS, full_key, "X", "X+F")
    rungs = [k for k in order if k in pin]
    family = [k for k in rungs if k != full_key]
    level = 1.0 - 0.05 / len(family)
    return {
        "rungs": rungs,
        "level": level,
        "vs_full": _pinball_rows(pin, {k: k for k in family}, index, level),
        "vs_below": {
            f"{a} -> {b}": ratio_row(pin[a], pin[b], index, SECONDARY_LEVEL)
            for a, b in zip(rungs[:-1], rungs[1:])
        },
    }


def horizon_gap_block(
    oracle: dict[str, np.ndarray],
    deployable: dict[str, np.ndarray],
    index: np.ndarray,
) -> dict:
    """Return the theory and estimation gaps of the horizon (pinball loss)."""
    full = subset_key(FULL)
    exact = oracle[full]
    return {
        "theory_pinball_upper_bound": estimate_row(exact, index),
        "estimation_gap": estimate_row(deployable[full] - exact, index),
        "by_condition": {
            name: estimate_row(deployable[f"swap-{name}"] - exact, index)
            for name in CONDITIONS
            if f"swap-{name}" in deployable
        },
    }
