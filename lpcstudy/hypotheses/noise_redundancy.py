"""Secondary question Q-N: does the noise sensitivity add information?

:func:`qn_noise_redundancy` compares models with and without the noise
sensitivity. Q-N is an estimate with a reading, not a verdict. See
:mod:`lpcstudy.hypotheses.criteria` for the result format.
"""

from __future__ import annotations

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

    The value ``l2_regularization=1.0`` is part of the design. It was in the
    pilot code, and it is documented here. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. ``early_stopping=False`` is explicit.
    For 10^4 samples or fewer, the default ``'auto'`` does the same, so no
    earlier result changes. The scikit-learn seed is ``sklearn_seed(seed,
    "qn-regressor")``.

    Parameters
    ----------
    seed : int
        Master seed (``config.seed``).

    Returns
    -------
    HistGradientBoostingRegressor
        Regressor that is not fitted.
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
    that is not better than the mean. The value is NaN if it is not defined:
    no rows, or a constant ``y``.

    Parameters
    ----------
    y, pred : np.ndarray
        Target and prediction, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.

    Returns
    -------
    float
        The coefficient of determination (dimensionless).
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

    This is the statistic of Q-N. ``F3`` is the model with three predictors,
    and ``F4`` adds the fourth. Each ``R^2`` is ``1 - SS_res / SS_tot``, with
    ``SS_tot`` about the mean of ``y[idx]``. Thus a resample with repeated
    rows needs only the resampled ``idx``. The value is NaN if the rows are
    empty or ``y`` is constant on them. The bootstrap then counts a failed
    resample.

    Parameters
    ----------
    y : np.ndarray
        Target, shape ``(n,)``.
    pred_three, pred_four : np.ndarray
        Predictions of the models with three and four columns, shape ``(n,)``.
    idx : np.ndarray
        Row indices. Repeats are permitted.

    Returns
    -------
    float
        ``R^2(F4) - R^2(F3)`` (dimensionless).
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

    Parameters
    ----------
    lower, upper : float
        Interval bounds (dimensionless).

    Returns
    -------
    str
        One of the four readings.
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

    Each of these cases has its own reason: too few test states, a NaN bound,
    and an infinite bound (the failed resamples are at or above the
    threshold).

    Parameters
    ----------
    lower, upper : float
        Interval bounds (dimensionless).
    n_test : int
        Number of test states in the domain of the target.

    Returns
    -------
    tuple of (str, str or None)
        The reading, and the reason or None.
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
    """Make sure that the Q-N inputs are valid, and return the three targets.

    :func:`qn_profile_block` and the profile ablation of
    ``lpcstudy.sensitivity.ablation`` use this function, so they fit and score
    the same targets.

    Parameters
    ----------
    x_train, x_test : np.ndarray
        Profiles, shape ``(n, 4)`` (dimensionless).
    w_train, w_test : np.ndarray
        Oracle weights ``w*(H_ref)`` in ``[0, 1]`` (dimensionless).
    log_t_train, log_t_test : np.ndarray
        Logs of the state horizons (horizons in steps).

    Returns
    -------
    dict
        ``logit_w_interior``, ``w_zero_indicator`` and ``log_horizon``. Each
        is ``(train domain, train target, test domain, test target)``. Outside
        its domain, a target holds a placeholder that the code never reads.

    Raises
    ------
    ValueError
        If the profiles do not have four columns, the lengths disagree, or
        ``w*`` is not finite or not in ``[0, 1]``.
    """
    if x_train.shape[1] != 4 or x_test.shape[1] != 4:
        raise ValueError("profiles need four columns")
    if not (
        len(x_train) == len(w_train) == len(log_t_train)
        and len(x_test) == len(w_test) == len(log_t_test)
    ):
        raise ValueError("profile, weight and horizon lengths disagree")
    for weight in (w_train, w_test):
        if (
            not np.all(np.isfinite(weight))
            or weight.min() < 0.0
            or weight.max() > 1.0
        ):
            raise ValueError("w* must be finite and inside [0, 1]")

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

    Q-N asks how much the fourth condition, noise sensitivity N, adds to the
    first three. See DEC-0008 A4 (definitions) in
    docs/agent/records/decisions.md. ``F3`` uses the first three columns of
    the profile, and ``F4`` uses all four. :func:`qn_regressor` fits each
    target under squared loss:

    * ``logit_w_interior``: ``logit w*``, trained on the interior training
      states (``0 < w* < 1``) and scored on the interior test states.
    * ``w_zero_indicator``: ``1{w* = 0}`` on all states, so ``R^2`` is the
      Brier skill score. Predictions outside ``[0, 1]`` are counted, not
      clipped.
    * ``log_horizon``: the log state horizon on all states, with no reading.

    The three intervals come from one bootstrap of a vector statistic, so
    they share the resample indices. Each resample applies the interior
    filter over all test states in time order. The failure rule applies.
    The intervals resample test states with the fitted models fixed, so they
    omit the training variability (v3, and Methods v2, section E3). The same
    integer ``boot_seed`` for several profiles gives them the same resamples.
    The reading of the first two targets is :func:`qn_reading` of the
    interval. With fewer than 50 test states in the domain, it is
    "undetermined" with a reason.

    Parameters
    ----------
    x_train, x_test : np.ndarray
        Profiles, shape ``(n, 4)``, of the training splits (construction plus
        calibration) and of the test split (dimensionless).
    w_train, w_test : np.ndarray
        Oracle weights ``w*(H_ref)`` in ``[0, 1]`` (dimensionless).
    log_t_train, log_t_test : np.ndarray
        Logs of the state horizons (horizons in steps).
    seed : int
        Master seed of :func:`qn_regressor`.
    n_resamples, block : int
        Number of resamples and block length (states).
    boot_seed : int or np.random.Generator
        Randomness of the resample indices.
    level : float, optional
        Confidence level, 95 %, because Q-N is an estimate (v3, section 7).
    capture : dict, optional
        The opt-in state dump. If given, the function puts in it references to
        arrays that it computed, keyed ``<target>/<name>``. For each target:
        the two predictions on each test state (``pred3``, ``pred4``), the
        target ``y`` (placeholder 0.0 outside its domain) and the ``domain``
        mask. No extra value is computed for the dump, and no value flows back.

    Returns
    -------
    dict
        ``logit_w_interior``, ``w_zero_indicator`` and ``log_horizon``. Each
        has ``r2_three``, ``r2_four``, ``delta_r2``, ``ci``,
        ``n_failed_resamples``, ``n_train`` and ``n_test``. The first two also
        have ``reading`` and ``reason``, and the indicator also has
        ``n_pred_outside_unit``. Also ``noise_sens_r2_from_three``: the ``R^2``
        of N predicted from the other three columns.

    Raises
    ------
    ValueError
        If the profiles do not have four columns, the lengths disagree, or
        ``w*`` is not finite or not in ``[0, 1]``.
    """
    targets = qn_targets(
        x_train, x_test, w_train, w_test, log_t_train, log_t_test
    )
    names = list(targets)
    pred3, pred4 = {}, {}
    for name, (rows_train, y_train, _, _) in targets.items():
        pred3[name] = (
            qn_regressor(seed)
            .fit(x_train[rows_train][:, :3], y_train[rows_train])
            .predict(x_test[:, :3])
        )
        pred4[name] = (
            qn_regressor(seed)
            .fit(x_train[rows_train], y_train[rows_train])
            .predict(x_test)
        )

    def stat(idx: np.ndarray) -> np.ndarray:
        """Return the three ``Delta R^2`` values of one resample ``idx``."""
        out = []
        for name in names:
            _, _, rows_test, y_test = targets[name]
            out.append(
                delta_r2(y_test, pred3[name], pred4[name], idx[rows_test[idx]])
            )
        return np.array(out)

    point, values = bootstrap_values(
        stat, len(w_test), n_resamples, block, boot_seed
    )
    if capture is not None:
        for name in names:
            _, _, rows_test, y_test = targets[name]
            capture.update(
                {
                    f"{name}/pred3": pred3[name],
                    f"{name}/pred4": pred4[name],
                    f"{name}/y": y_test,
                    f"{name}/domain": rows_test,
                }
            )
    out: dict = {}
    for col, name in enumerate(names):
        rows_train, _, rows_test, y_test = targets[name]
        full = np.flatnonzero(rows_test)
        interval, n_failed = interval_block(values[:, col], level)
        entry = {
            "r2_three": r_squared(y_test, pred3[name], full),
            "r2_four": r_squared(y_test, pred4[name], full),
            "delta_r2": float(point[col]),
            "ci": interval,
            "n_failed_resamples": n_failed,
            "n_train": int(rows_train.sum()),
            "n_test": int(rows_test.sum()),
        }
        if name != "log_horizon":
            entry["reading"], entry["reason"] = qn_reading_reason(
                interval[0], interval[1], entry["n_test"]
            )
        if name == "w_zero_indicator":
            entry["n_pred_outside_unit"] = {
                "three": int(np.sum((pred3[name] < 0.0) | (pred3[name] > 1.0))),
                "four": int(np.sum((pred4[name] < 0.0) | (pred4[name] > 1.0))),
            }
        out[name] = entry
    n_pred = (
        qn_regressor(seed)
        .fit(x_train[:, :3], x_train[:, 3])
        .predict(x_test[:, :3])
    )
    out["noise_sens_r2_from_three"] = r_squared(
        x_test[:, 3], n_pred, np.arange(len(x_test))
    )
    return out


QN_PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two Q-N profiles: oracle (primary) and deployable (secondary)."""


def qn_data(cell: Cell, rules: FittedRules, config: StudyConfig) -> dict:
    """Return the training and test data of Q-N for the two profiles.

    The training data are the construction split, then the calibration
    split. The test data are the test split. The targets are ``w*(H_ref)``
    and the log characteristic horizon of the oracle hybrid at
    ``primary_threshold`` (:func:`state_horizon_target`). The oracle profile
    is :func:`oracle_profile`. The deployable profile is the first
    evaluation draw of :func:`deployable_profile`. :func:`qn_noise_redundancy`
    and the profile ablation use this function, so they see the same arrays.
    The function draws no random numbers.

    Parameters
    ----------
    cell : Cell
        Core cell.
    rules : FittedRules
        Fitted rules, with the seed proxies of the deployable profile.
    config : StudyConfig
        Study configuration.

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


def qn_noise_redundancy(
    cell: Cell,
    rules: FittedRules,
    config: StudyConfig,
    dump: StateDump | None = None,
) -> dict:
    """Estimate Q-N: can noise sensitivity reduce to the other three conditions?

    Q-N is "How much does N add to the other three?" (v3, section 2). It is
    an estimate, not a pass or fail criterion (v3, section 7). The comparison
    is nested and out of sample. The models train on the construction and
    calibration states and score on the test states. This occurs for the
    oracle profile (primary) and the deployable profile (secondary). See
    :func:`qn_profile_block` for the three targets, the intervals and the
    readings. All targets and the two profiles share the resamples. Each
    profile has a new ``make_rng(config.seed, system, "bootstrap", "Q-N")``,
    because a shared generator would advance. The result gives the counts of
    ``w* = 0`` and ``w* = 1`` over the test states.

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
        targets and the predictions of the two models, for each profile kind.
        It changes no computed value.

    Returns
    -------
    dict
        ``role`` ("estimate"), ``primary`` ("oracle"), ``n_w_zero``,
        ``n_w_one``, ``n_test``, ``threshold`` (a text description of the
        reading table), and the blocks ``oracle`` and ``deployable`` of
        :func:`qn_profile_block`.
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
    out["threshold"] = (
        "estimate, no pass/fail: reading of the oracle Delta R^2 interval for "
        "the interior logit and for 1{w*=0} by the table of v3 section 7 "
        "(upper bound < 0.05 and lower bound <= 0: reduces; lower bound > 0 "
        "and upper bound < 0.05: distinct but small; lower bound > 0 and upper "
        "bound >= 0.05: substantial; otherwise undetermined)"
    )
    return out
