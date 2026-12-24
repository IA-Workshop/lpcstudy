"""Make the tables of the horizon decision (experiments A and D)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lpcstudy.phase_j.context import Context, setting_record
from lpcstudy.phase_j.estimates import (
    FULL,
    SHAPLEY_LEVEL,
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
    ctx: Context,
    kind: str,
    results: dict[str, FitResult],
    train: Crossing,
    test: Crossing,
) -> dict:
    """Return the A and D results for the horizon decision on one profile.

    ``results`` maps the job keys of :func:`horizon_jobs` to their fits.
    ``train`` and ``test`` are the crossings of the two splits. The result
    keeps the pinball losses under ``_pinball`` for
    :func:`horizon_gap_block`.
    """
    data, index = ctx.data, ctx.index
    cap = float(np.log(data.h_max))
    preds, counts = _fitted_quantiles(results, cap)
    r = 1 if kind == "oracle" else data.n_draws
    preds["none"] = np.broadcast_to(
        np.quantile(train.y, TAUS), (len(test.y), r, 3)
    ).copy()
    counts["none"] = {"n_crossed": 0, "n_capped": 0, "fit": "closed form"}
    preds["lyapunov"], counts["lyapunov"], t0_test = _lyapunov_quantiles(
        data, kind, train, cap
    )
    c_row = _concordance_rows(data, test, index)
    pin = {k: pinball(test.y, v[..., 1], 0.5) for k, v in preds.items()}
    return {
        "profile": kind,
        "target": "Y = ln min(T_c, H_max), oracle hybrid at theta",
        "n_states": len(test.y),
        "n_censored": int((~test.event).sum()),
        "share_censored": float(np.mean(~test.event)),
        "rows": {
            name: {
                "pinball_0.5": float(pin[name].mean()),
                "c_index": c_row(q[..., 1]),
                "coverage": {
                    f"{tau:g}": coverage(test.y, test.event, q[..., i], cap)
                    for i, tau in enumerate(TAUS)
                },
                "coverage_80": interval_coverage(
                    test.y, test.event, q[..., 0], q[..., 2], cap
                ),
                **counts[name],
            }
            for name, q in preds.items()
        },
        # Undefined form: T0 = inf, ties count 1/2.
        "lyapunov_rank": c_row(t0_test),
        "drop_one": _pinball_rows(
            pin,
            {
                name: subset_key(tuple(c for c in FULL if c != j))
                for j, name in enumerate(CONDITIONS)
            },
            index,
            1.0 - 0.05 / len(CONDITIONS),
        ),
        "shapley_pinball": shapley_rows(
            {s: pin[subset_key(s)] for s in SUBSETS}, index
        ),
        "ladder": _horizon_ladder(pin, index),
        "_pinball": pin,
    }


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
    data: SystemData, kind: str, train: Crossing, cap: float
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Return the Lyapunov-time quantiles (M-5), their counts and ``T0``.

    The rule has six constants and no fitted function of the profile: the
    residual quantiles where ``T0`` is defined, and the target quantiles where
    it is not. ``T0`` (steps) is the one of the test states.
    """
    (t0_train, ok_train), (t0_test, ok_test) = (
        lyapunov_horizon(
            profile_inputs(data, kind, split),
            data.noise,
            data.theta,
            data.steps_per_lt,
        )
        for split in ("train", "test")
    )
    y_rows = np.broadcast_to(train.y[:, None], ok_train.shape)
    residual = np.quantile(y_rows[ok_train] - np.log(t0_train[ok_train]), TAUS)
    undefined = np.quantile(
        y_rows[~ok_train] if (~ok_train).any() else train.y, TAUS
    )
    ordered, crossed = rearrange(
        np.where(
            ok_test[..., None],
            np.log(np.where(ok_test, t0_test, 1.0))[..., None] + residual,
            undefined,
        )
    )
    counts = {
        "n_crossed": crossed,
        "n_capped": int(np.sum(ordered > cap)),
        "n_undefined_train": int((~ok_train).sum()),
        "n_undefined_test": int((~ok_test).sum()),
        "fit": "6 constants",
    }
    return np.minimum(ordered, cap), counts, t0_test


def _concordance_rows(
    data: SystemData, test: Crossing, index: np.ndarray
) -> Callable[[np.ndarray], dict]:
    """Return the function that gives the C-index row of a horizon score.

    The comparable pairs and their resampled totals are computed once, because
    every score shares them.
    """
    comparable = comparable_pairs(np.minimum(test.T_c, data.h_max), test.event)
    count_matrix = _count_matrix(index, len(test.y))

    def resampled_total(pairs: np.ndarray) -> np.ndarray:
        """Return the pair total of each bootstrap resample."""
        return np.einsum(
            "bi,ij,bj->b", count_matrix, pairs, count_matrix, optimize=True
        )

    totals = resampled_total(comparable.astype(float))

    def c_row(score: np.ndarray) -> dict:
        """Return Harrell's C of a score, with its bootstrap interval."""
        k = concordance_matrix(score) * comparable
        point = (
            float(k.sum() / comparable.sum())
            if comparable.any()
            else float("nan")
        )
        values = safe_ratio(resampled_total(k), totals)
        row = {
            "c_index": finite_or_none(point),
            **interval_record(values, SHAPLEY_LEVEL),
        }
        row.pop("ci_raw")
        return row

    return c_row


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
            f"{a} -> {b}": ratio_row(pin[a], pin[b], index, SHAPLEY_LEVEL)
            for a, b in zip(rungs[:-1], rungs[1:])
        },
    }


def _count_matrix(index: np.ndarray, n: int) -> np.ndarray:
    """Return how often each state occurs in each resample, ``(B, n)``."""
    out = np.zeros((len(index), n))
    rows = np.repeat(np.arange(len(index)), index.shape[1])
    np.add.at(out, (rows, index.ravel()), 1.0)
    return out


def horizon_gap_block(ctx: Context, oracle: dict, deployable: dict) -> dict:
    """Return the theory and estimation gaps of the horizon (pinball loss)."""
    index = ctx.index
    o, d = oracle["_pinball"], deployable["_pinball"]
    out = {
        "theory_pinball_upper_bound": estimate_row(o["ROIN"], index),
        "estimation_gap": estimate_row(d["ROIN"] - o["ROIN"], index),
        "by_condition": {},
    }
    for name in CONDITIONS:
        key = f"swap-{name}"
        if key in d:
            out["by_condition"][name] = estimate_row(d[key] - o["ROIN"], index)
    return out
