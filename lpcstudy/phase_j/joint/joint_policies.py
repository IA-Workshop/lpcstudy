"""Compare policies that make both decisions together (C3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j import allocation_scores
from lpcstudy.phase_j import estimates
from lpcstudy.phase_j import horizon_scores
from lpcstudy.phase_j import jobs
from lpcstudy.phase_j import system_data
from lpcstudy.phase_j.joint.inputs import (
    JointInputs,
    MOMENTS,
    StageOne,
    split_crossing,
)
from lpcstudy.phase_j.joint.policies import (
    false_trust,
    full_grid_weight,
    leaf_quantiles,
    quantile_triplet,
    realized_policy_horizon,
)
from lpcstudy.phase_j.joint.retention import horizon_score

FULL_SYSTEM = "g(F-hat) + h(F-hat)"
REFERENCE_POLICY = "A2 + constant"
POLICY_METRICS = (
    "false_trust_realized",
    "false_trust_characteristic",
    "trusted_lt",
)


@dataclass(frozen=True)
class Policy:
    """One joint policy on the test states.

    ``weight`` is the analog weight at the evaluation horizons, ``weight_full``
    the weight on ``1..H_max``, and ``log_q01`` the 10% quantile of the
    predicted horizon (log steps).
    """

    weight: np.ndarray
    weight_full: np.ndarray
    log_q01: np.ndarray


@dataclass(frozen=True)
class HorizonModel:
    """Predicted horizon quantiles of one hybrid and their constant rival."""

    quantiles: np.ndarray
    constant: np.ndarray
    n_crossed: int
    n_capped: int


def c3_record(
    inputs: JointInputs,
    arrays: dict[str, np.ndarray],
    one: StageOne,
    two: dict,
    index: np.ndarray,
) -> tuple[dict, dict[str, horizon_scores.Crossing]]:
    """Return C3 and the crossing times whose counts the checks report."""
    data = inputs.data
    a2_model = _horizon_model(
        [one.results[("hA2", tau)].pred for tau in jobs.TAUS],
        inputs.a2_train.y[:, 0],
        inputs.cap,
    )
    g_model = _horizon_model(
        [two[("hg", tau)].pred for tau in jobs.TAUS], one.g_train.y, inputs.cap
    )
    log_leaf_q01, leaf_record, leaf_cross = _leaf_horizon(inputs, arrays)
    policies = _joint_policies(inputs, one, a2_model, g_model, log_leaf_q01)
    per_state = {
        name: _policy_states(data, arrays, policy, inputs.cap)
        for name, policy in policies.items()
    }
    a2_test = split_crossing(data, data.test, inputs.a2_full)
    g_test = split_crossing(data, data.test, policies[FULL_SYSTEM].weight_full)
    a2_row = _horizon_model_row(
        a2_model, a2_test.y[:, 0], a2_test.event[:, 0], index, inputs.cap
    )
    a2_row["c_index"] = horizon_scores.harrell_c(
        np.minimum(a2_test.T_c[:, 0], data.h_max),
        a2_test.event[:, 0],
        a2_model.quantiles[..., 1],
    )[0]
    record = {
        "profile": "deployable",
        "policies": _policy_rows(inputs, policies, per_state, index),
        "full_minus_comparator": _policy_contrasts(per_state, index),
        "horizon_models": {
            "h_A2(F-hat)": a2_row,
            "h_g(F-hat)": _horizon_model_row(
                g_model, g_test.y, g_test.event, index, inputs.cap
            ),
        },
        "km_leaf": leaf_record,
        "notes": [
            "A4 + KM leaf: characteristic horizon of the calibration A4 hybrid "
            "per pair (the dump has no per-draw calibration errors on 1..H_max)",
            "g(F-hat) on 1..H_max: linear in ln H between the five horizons, "
            "constant beyond them",
            "false trust: q_0.1 capped at H_max; censored paths never count",
        ],
    }
    crossings = {
        "a2_train": inputs.a2_train,
        "g_train": one.g_train,
        "a2_test": a2_test,
        "g_test": g_test,
        "calibration_a4": leaf_cross,
    }
    return record, crossings


def _horizon_model(
    preds: list[np.ndarray], y_train: np.ndarray, cap: float
) -> HorizonModel:
    """Return the ordered, capped quantiles beside the training quantiles."""
    q, crossed, capped = quantile_triplet(preds, cap)
    constant = np.minimum(np.quantile(y_train, jobs.TAUS), cap)
    return HorizonModel(q, constant, crossed, capped)


def _leaf_horizon(
    inputs: JointInputs, arrays: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict, horizon_scores.Crossing]:
    """Return the A4 leaf quantile per test pair (log steps, capped).

    The quantile is the Kaplan-Meier 10% quantile of the characteristic
    horizon of the A4 hybrid over the calibration pairs of the leaf. The leaf
    record and the calibration crossing times come with it.
    """
    data = inputs.data
    calibration = {k: arrays[f"split/calibration/{k}"] for k in MOMENTS}
    # The A4 formula (WU-0048 check).
    weight = allocation_scores.separation_weight(
        arrays["split/calibration/profile_deployable"]
    )
    cross = split_crossing(
        data, calibration, np.repeat(weight[:, :, None], data.h_max, axis=2)
    )
    leaf_q, record = leaf_quantiles(
        arrays["core/a5_leaf_calibration"],
        cross.T,
        cross.event,
        arrays["core/a5_leaf"],
        data.h_max,
    )
    return np.minimum(np.log(leaf_q), inputs.cap), record, cross


def _joint_policies(
    inputs: JointInputs,
    one: StageOne,
    a2_model: HorizonModel,
    g_model: HorizonModel,
    log_leaf_q01: np.ndarray,
) -> dict[str, Policy]:
    """Return the four policies of C3 (see the module docstring)."""
    data = inputs.data
    pairs = (len(inputs.test_cross.y), data.n_draws)
    at_horizons = (*pairs, len(data.horizons))
    full_grid = (*pairs, data.h_max)
    a2_weight = np.broadcast_to(inputs.a2_full[data.horizons - 1], at_horizons)
    a2_grid = np.broadcast_to(inputs.a2_full, full_grid)
    a4 = data.test["a4_weight"][:, :, :1]
    g_weight = one.weights[("g", "deployable", "test")]
    return {
        REFERENCE_POLICY: Policy(
            a2_weight, a2_grid, np.full(pairs, a2_model.constant[0])
        ),
        "A2 + h(F-hat)": Policy(a2_weight, a2_grid, a2_model.quantiles[..., 0]),
        "A4 + KM leaf": Policy(
            np.broadcast_to(a4, at_horizons),
            np.broadcast_to(a4, full_grid),
            log_leaf_q01,
        ),
        FULL_SYSTEM: Policy(
            g_weight,
            full_grid_weight(g_weight, data.horizons, data.h_max),
            g_model.quantiles[..., 0],
        ),
    }


def _policy_states(
    data: system_data.SystemData,
    arrays: dict[str, np.ndarray],
    policy: Policy,
    cap: float,
) -> dict:
    """Return the per-state trust metrics of one policy and their counts."""
    durations, events = realized_policy_horizon(
        policy.weight_full,
        *(
            arrays[f"split/test/{k}"]
            for k in ("cp_err_full", "plp_err_full", "verify_noise")
        ),
        data.theta,
    )
    cross = split_crossing(data, data.test, policy.weight_full)
    q01 = policy.log_q01
    return {
        "false_trust_realized": false_trust(np.log(durations), events, q01),
        "false_trust_characteristic": false_trust(cross.y, cross.event, q01),
        "trusted_lt": np.mean(np.exp(q01), axis=1) / data.steps_per_lt,
        "n_q_at_cap": int(np.sum(q01 >= cap)),
        "share_realized_censored": float(np.mean(~events)),
        "share_characteristic_censored": float(np.mean(~cross.event)),
    }


def _policy_rows(
    inputs: JointInputs,
    policies: dict[str, Policy],
    per_state: dict[str, dict],
    index: np.ndarray,
) -> dict[str, dict]:
    """Return the table rows of every policy, with the MSE ratio to A2."""
    scores = {
        name: [
            horizon_score(
                inputs,
                np.ascontiguousarray(policy.weight[..., c]),
                c,
                realized=True,
            )
            for c in inputs.targets
        ]
        for name, policy in policies.items()
    }
    rows = {}
    for name, states in per_state.items():
        rows[name] = {
            "mse": _policy_mse(
                inputs, scores[name], scores[REFERENCE_POLICY], index
            ),
            "false_trust_realized": estimates.estimate_row(
                states["false_trust_realized"], index
            ),
            "false_trust_characteristic": estimates.estimate_row(
                states["false_trust_characteristic"], index
            ),
            "mean_trusted_lt": estimates.estimate_row(
                states["trusted_lt"], index
            ),
            "n_q_at_cap": states["n_q_at_cap"],
            "share_realized_censored": states["share_realized_censored"],
            "share_characteristic_censored": states[
                "share_characteristic_censored"
            ],
        }
    return rows


def _policy_mse(
    inputs: JointInputs,
    scores: list[allocation_scores.AllocScore],
    references: list[allocation_scores.AllocScore],
    index: np.ndarray,
) -> dict[str, dict]:
    """Return the MSE of one policy and its ratio to A2, per horizon."""
    data = inputs.data
    rows = {}
    for c, h in enumerate(data.horizons):
        test, score, ref = inputs.targets[c][1], scores[c], references[c]
        rows[str(int(h))] = {
            "horizon": data.horizon_label(int(h)),
            "mse": float(score.mse.mean()),
            "ratio_to_A2": estimates.ratio_row(
                score.mse,
                ref.mse,
                index,
                estimates.SHAPLEY_LEVEL,
                n_eff=estimates.guard_sizes(
                    test.kappa, ref.subst - test.v_star
                ),
            ),
            "n_pred_clipped": score.n_clipped,
        }
    return rows


def _policy_contrasts(
    per_state: dict[str, dict], index: np.ndarray
) -> dict[str, dict]:
    """Return the full system minus every other policy, paired per state."""
    full = per_state[FULL_SYSTEM]
    return {
        name: {
            key: estimates.estimate_row(full[key] - states[key], index)
            for key in POLICY_METRICS
        }
        for name, states in per_state.items()
        if name != FULL_SYSTEM
    }


def _horizon_model_row(
    model: HorizonModel,
    y: np.ndarray,
    event: np.ndarray,
    index: np.ndarray,
    cap: float,
) -> dict:
    """Score a horizon model on its own characteristic target ``y``."""
    q = model.quantiles
    pin = horizon_scores.pinball(y, q[..., 1], 0.5)
    pin_constant = horizon_scores.pinball(
        y, np.full(q.shape[:2], model.constant[1]), 0.5
    )
    return {
        "pinball": float(pin.mean()),
        "pinball_constant": float(pin_constant.mean()),
        "pinball_ratio_constant_over_model": estimates.ratio_row(
            pin_constant, pin, index, estimates.SHAPLEY_LEVEL
        ),
        "coverage": {
            f"{tau:g}": horizon_scores.coverage(y, event, q[..., i], cap)
            for i, tau in enumerate(jobs.TAUS)
        },
        "n_crossed": model.n_crossed,
        "n_capped": model.n_capped,
    }
