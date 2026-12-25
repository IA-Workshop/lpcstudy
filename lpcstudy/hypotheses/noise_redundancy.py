"""Secondary question Q-N: does the noise sensitivity add information?

Q-N is "How much does N add to the other three?" (v3, section 2), where N is
the noise sensitivity, the fourth condition. The model ``F3`` predicts from
three conditions, and ``F4`` adds N. The answer is the gain ``Delta R^2`` of
F4 over F3, out of sample: the models train on the construction and
calibration states and score on the test states.

Q-N is an estimate with a reading, not a verdict (v3, section 7). The
intervals resample test states with the fitted models fixed, so they omit the
training variability (v3; Methods v2, section E3). See DEC-0008 A4
(definitions) in docs/agent/records/decisions.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import state_horizon_target
from lpc.blend.weight import oracle_weight
from lpc.randomness import make_rng, sklearn_seed
from lpcstudy.config import StudyConfig
from lpcstudy.dump.state_dump import StateDump
from lpcstudy.hypotheses.criteria import interval_block, masked_logit
from lpcstudy.records import Cell, FittedRules, oracle_profile
from lpcstudy.statistics.bootstrap import bootstrap_values
from lpcstudy.statistics.verdicts import MIN_STATES

QN_SMALL = 0.05
"""Q-N bound between a small and a substantial gain (v3, section 7).

The gain is ``Delta R^2`` (dimensionless).
"""


def qn_regressor(seed: int) -> HistGradientBoostingRegressor:
    """Return the gradient-boosted regressor of Q-N (Methods v2, section M10).

    ``l2_regularization=1.0`` is part of the design (DEC-0008 A4).
    ``early_stopping=False`` is what the default ``'auto'`` does for 10^4
    samples or fewer, so no earlier result changes.

    Parameters
    ----------
    seed : int
        Master seed (``config.seed``).
    """
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=sklearn_seed(seed, "qn-regressor"),
    )


def r_squared(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> float:
    """Return ``1 - SS_res / SS_tot`` of ``pred`` against ``y`` on rows ``idx``.

    This is the coefficient of determination: 1 for a perfect fit, 0 for a fit
    that is not better than the mean. The value is NaN if it is not defined: no
    rows, or a constant ``y``.

    Parameters
    ----------
    y, pred : np.ndarray
        Target and prediction, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.
    """
    if idx.size == 0:
        return float("nan")
    total = np.sum((y[idx] - y[idx].mean()) ** 2)
    if total == 0.0:
        return float("nan")
    return float(1.0 - np.sum((y[idx] - pred[idx]) ** 2) / total)


def delta_r2(
    y: np.ndarray,
    pred_three: np.ndarray,
    pred_four: np.ndarray,
    idx: np.ndarray,
) -> float:
    """Return the out-of-sample gain ``R^2(F4) - R^2(F3)`` on rows ``idx``.

    ``SS_tot`` is about the mean of ``y[idx]``, so a resample needs only its
    ``idx``. A NaN counts as a failed resample.

    Parameters
    ----------
    y : np.ndarray
        Target, shape ``(n,)``.
    pred_three, pred_four : np.ndarray
        Predictions of the two models, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.
    """
    return r_squared(y, pred_four, idx) - r_squared(y, pred_three, idx)


def qn_reading(lower: float, upper: float) -> str:
    """Return the reading of a Q-N interval for ``Delta R^2`` (v3, section 7).

    A *reading* is the fixed words for an interval. It is not a pass or fail
    verdict. The code compares the unrounded float64 bounds:

    * upper bound < 0.05 and lower bound <= 0: ``"reduces"`` (N reduces to
      the other three conditions),
    * lower bound > 0 and upper bound < 0.05: ``"distinct but small"``,
    * lower bound > 0 and upper bound >= 0.05: ``"substantial"``,
    * all other cases, a NaN bound included: ``"undetermined"``.

    The table is pre-registered. Keep the strict and non-strict comparisons
    exactly as they are.
    """
    if np.isnan(lower) or np.isnan(upper):
        return "undetermined"
    if upper < QN_SMALL and lower <= 0.0:
        return "reduces"
    if lower > 0.0 and upper < QN_SMALL:
        return "distinct but small"
    if lower > 0.0 and upper >= QN_SMALL:
        return "substantial"
    return "undetermined"


def qn_reading_reason(
    lower: float, upper: float, n_test: int
) -> tuple[str, str | None]:
    """Return the Q-N reading, and the reason if the cause is not the table.

    The reason names too few test states, a NaN bound, or an infinite bound (the
    failed resamples are at or above the threshold).

    Parameters
    ----------
    lower, upper : float
        Interval bounds (dimensionless).
    n_test : int
        Number of test states in the domain of the target.
    """
    if n_test < MIN_STATES:
        return "undetermined", f"n_states < {MIN_STATES}"
    reading = qn_reading(lower, upper)
    if np.isnan(lower) or np.isnan(upper):
        return reading, "not computable"
    if np.isinf(lower) or np.isinf(upper):
        return reading, "failed resamples >= threshold"
    return reading, None


def qn_targets(
    x_train: np.ndarray,
    x_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
    log_t_train: np.ndarray,
    log_t_test: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return the three Q-N targets, after a check of the inputs.

    The profile ablation of ``lpcstudy.sensitivity.ablation`` uses this function
    too. Each target is ``(train domain, train target, test domain, test
    target)``. Outside its domain, a target holds a placeholder that the code
    never reads:

    * ``logit_w_interior``: ``logit w*`` where ``0 < w* < 1``.
    * ``w_zero_indicator``: ``1{w* = 0}`` on all states, so ``R^2`` is the Brier
      skill score.
    * ``log_horizon``: the log state horizon on all states, with no reading.

    Parameters
    ----------
    x_train, x_test, w_train, w_test : np.ndarray
        Profiles ``(n, 4)``, and weights ``w*(H_ref)`` (dimensionless).
    log_t_train, log_t_test : np.ndarray
        Logs of the state horizons (horizons in steps).
    """
    _check_inputs((x_train, w_train, log_t_train), (x_test, w_test, log_t_test))
    interior_train = (w_train > 0.0) & (w_train < 1.0)
    interior_test = (w_test > 0.0) & (w_test < 1.0)
    everywhere_train = np.ones(len(w_train), bool)
    everywhere_test = np.ones(len(w_test), bool)
    return {
        "logit_w_interior": (
            interior_train,
            masked_logit(w_train, interior_train),
            interior_test,
            masked_logit(w_test, interior_test),
        ),
        "w_zero_indicator": (
            everywhere_train,
            (w_train == 0.0).astype(float),
            everywhere_test,
            (w_test == 0.0).astype(float),
        ),
        "log_horizon": (
            everywhere_train,
            log_t_train,
            everywhere_test,
            log_t_test,
        ),
    }


def _check_inputs(*splits: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Refuse a profile, weight or horizon array that is not valid.

    Raises
    ------
    ValueError
        If a profile does not have four columns, the lengths disagree, or
        ``w*`` is not finite or not in ``[0, 1]``.
    """
    if any(profile.shape[1] != 4 for profile, _, _ in splits):
        raise ValueError("profiles need four columns")
    if any(not len(x) == len(w) == len(log_t) for x, w, log_t in splits):
        raise ValueError("profile, weight and horizon lengths disagree")
    for _, weight, _ in splits:
        if (
            not np.all(np.isfinite(weight))
            or weight.min() < 0.0
            or weight.max() > 1.0
        ):
            raise ValueError("w* must be finite and inside [0, 1]")


def qn_profile_block(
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
    level: float = 0.95,
    capture: dict | None = None,
) -> dict:
    """Return the Q-N gains ``Delta R^2`` of F4 over F3 for one profile.

    The arrays are those of :func:`qn_targets`. The three intervals share the
    resamples ``boot_seed``. ``seed`` is the master seed of the regressor.
    ``noise_sens_r2_from_three`` is the ``R^2`` of N predicted from the other
    three columns.

    ``capture`` is the opt-in state dump. It receives references to the
    predictions, the target and the domain, keyed ``<target>/<name>``. No value
    flows back.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    model = qn_regressor(seed)
    fits = {
        name: _fit_target(model, x_train, x_test, target)
        for name, target in targets.items()
    }
    point, values = bootstrap_values(
        lambda idx: np.array([fit.gain(idx) for fit in fits.values()]),
        len(w_test),
        n_resamples,
        block,
        boot_seed,
    )
    if capture is not None:
        for name, fit in fits.items():
            capture.update(fit.dump(name))
    out: dict = {}
    for col, (name, fit) in enumerate(fits.items()):
        interval = interval_block(values[:, col], level)
        out[name] = _gain_entry(name, fit, float(point[col]), interval)
    predicted = model.fit(x_train[:, :3], x_train[:, 3]).predict(x_test[:, :3])
    out["noise_sens_r2_from_three"] = r_squared(
        x_test[:, 3], predicted, np.arange(len(x_test))
    )
    return out


@dataclass(frozen=True)
class _TargetFit:
    """Hold the two predictions of one target on the test states.

    Attributes
    ----------
    pred_three, pred_four : np.ndarray
        Predictions of F3 and F4 on each test state.
    y : np.ndarray
        Target, with a placeholder outside its domain.
    domain : np.ndarray
        Mask of the test states of the target.
    n_train : int
        Number of training states of the target.
    """

    pred_three: np.ndarray
    pred_four: np.ndarray
    y: np.ndarray
    domain: np.ndarray
    n_train: int

    def gain(self, idx: np.ndarray) -> float:
        """Return ``Delta R^2`` on the states of ``idx`` in the domain."""
        rows = idx[self.domain[idx]]
        return delta_r2(self.y, self.pred_three, self.pred_four, rows)

    def dump(self, name: str) -> dict[str, np.ndarray]:
        """Return the arrays of the state dump, keyed ``<name>/<array>``."""
        return {
            f"{name}/pred3": self.pred_three,
            f"{name}/pred4": self.pred_four,
            f"{name}/y": self.y,
            f"{name}/domain": self.domain,
        }


def _fit_target(
    model: HistGradientBoostingRegressor,
    x_train: np.ndarray,
    x_test: np.ndarray,
    target: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> _TargetFit:
    """Fit F3 and F4 to one target of :func:`qn_targets` under squared loss.

    Each ``fit`` starts again from the fixed seed of ``model``, so the order of
    the fits has no effect.
    """
    rows_train, y_train, rows_test, y_test = target
    x, y = x_train[rows_train], y_train[rows_train]
    return _TargetFit(
        pred_three=model.fit(x[:, :3], y).predict(x_test[:, :3]),
        pred_four=model.fit(x, y).predict(x_test),
        y=y_test,
        domain=rows_test,
        n_train=int(rows_train.sum()),
    )


def _gain_entry(
    name: str,
    fit: _TargetFit,
    gain: float,
    interval: tuple[list[float], int],
) -> dict:
    """Return the result of one target, with a reading except for the horizon.

    Predictions of the indicator outside ``[0, 1]`` are counted, not clipped.
    """
    bounds, n_failed = interval
    rows = np.flatnonzero(fit.domain)
    entry = {
        "r2_three": r_squared(fit.y, fit.pred_three, rows),
        "r2_four": r_squared(fit.y, fit.pred_four, rows),
        "delta_r2": gain,
        "ci": bounds,
        "n_failed_resamples": n_failed,
        "n_train": fit.n_train,
        "n_test": int(rows.size),
    }
    if name != "log_horizon":
        entry["reading"], entry["reason"] = qn_reading_reason(
            *bounds, entry["n_test"]
        )
    if name == "w_zero_indicator":
        entry["n_pred_outside_unit"] = {
            "three": _count_outside_unit(fit.pred_three),
            "four": _count_outside_unit(fit.pred_four),
        }
    return entry


def _count_outside_unit(values: np.ndarray) -> int:
    """Return the number of values outside ``[0, 1]``."""
    return int(np.sum((values < 0.0) | (values > 1.0)))


QN_PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two Q-N profiles: oracle (primary) and deployable (secondary)."""


def qn_data(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Return the training and test data of Q-N for the two profiles.

    The training data are the construction split, then the calibration split.
    The targets are ``w*(H_ref)`` and the log characteristic horizon of the
    oracle hybrid at ``primary_threshold``. The deployable profile is its first
    evaluation draw. The profile ablation uses this function too, so it sees
    the same arrays. The function draws no random numbers.

    Returns
    -------
    dict
        ``w_train``, ``w_test``, ``log_t_train`` and ``log_t_test``, and for
        each kind of ``QN_PROFILES`` the pair ``(x_train, x_test)``.
    """
    col = config.reference_horizon - 1
    lt = config.steps_per_lyapunov

    def targets(split: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``w*(H_ref)`` and the log state horizon of one split."""
        m = cell.splits[split].moments
        t = state_horizon_target(m, cell.noise, config.primary_threshold)
        return oracle_weight(m)[:, col], np.log(t)

    def profiles(kind: str, split: str) -> np.ndarray:
        """Return the oracle or deployable profile of one split."""
        if kind == "oracle":
            return oracle_profile(cell, split, config)
        ev = cell.splits[split].evals
        return deployable_profile(ev, rules.proxies, cell.noise, lt)[:, 0, :]

    train_splits = ("construction", "calibration")
    pairs = [targets(s) for s in train_splits]
    w_test, log_t_test = targets("test")
    out: dict = {
        "w_train": np.concatenate([w for w, _ in pairs]),
        "w_test": w_test,
        "log_t_train": np.concatenate([t for _, t in pairs]),
        "log_t_test": log_t_test,
    }
    for kind in QN_PROFILES:
        out[kind] = (
            np.concatenate([profiles(kind, s) for s in train_splits]),
            profiles(kind, "test"),
        )
    return out


QN_THRESHOLD = (
    "estimate, no pass/fail: reading of the oracle Delta R^2 interval for "
    "the interior logit and for 1{w*=0} by the table of v3 section 7 "
    "(upper bound < 0.05 and lower bound <= 0: reduces; lower bound > 0 "
    "and upper bound < 0.05: distinct but small; lower bound > 0 and upper "
    "bound >= 0.05: substantial; otherwise undetermined)"
)
"""Text of the result that states the reading table."""


def qn_noise_redundancy(
    cell: Cell,
    rules: FittedRules,
    config: StudyConfig,
    dump: StateDump | None = None,
) -> dict:
    """Estimate Q-N: can noise sensitivity reduce to the other three conditions?

    The oracle profile is primary and the deployable profile is secondary. Each
    profile has an equal new generator, so both use the same resamples.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies of the deployable profile.
    config : StudyConfig
        Study configuration.
    dump : StateDump, optional
        The opt-in state dump. It receives copies of the test profile, the
        targets and the predictions, and it changes no computed value.
    """
    data = qn_data(cell, rules, config)
    w_train, w_test = data["w_train"], data["w_test"]
    log_t_train, log_t_test = data["log_t_train"], data["log_t_test"]
    out: dict = {
        "role": "estimate",
        "primary": "oracle",
        "n_w_zero": int(np.sum(w_test == 0.0)),
        "n_w_one": int(np.sum(w_test == 1.0)),
        "n_test": int(len(w_test)),
    }
    for kind in QN_PROFILES:
        x_train, x_test = data[kind]
        captured: dict | None = None if dump is None else {}
        out[kind] = qn_profile_block(
            x_train,
            x_test,
            w_train,
            w_test,
            log_t_train,
            log_t_test,
            seed=config.seed,
            n_resamples=config.bootstrap_resamples,
            block=config.bootstrap_block,
            boot_seed=make_rng(config.seed, cell.system, "bootstrap", "Q-N"),
            capture=captured,
        )
        if dump is not None and captured is not None:
            dump.record_qn(
                cell.system,
                kind,
                {
                    "x_test": x_test,
                    "w_star": w_test,
                    "log_t": log_t_test,
                    **captured,
                },
            )
    out["threshold"] = QN_THRESHOLD
    return out
