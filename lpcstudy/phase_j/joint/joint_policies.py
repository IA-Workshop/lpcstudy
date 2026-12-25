"""Compare policies that make both decisions together (C3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.acceptance import SECONDARY_LEVEL
from lpcstudy.phase_j import estimates
from lpcstudy.phase_j.allocation_scores import AllocScore, separation_weight
from lpcstudy.phase_j.horizon_scores import (
    Crossing,
    coverage,
    harrell_c,
    pinball,
)
from lpcstudy.phase_j.jobs import TAUS
from lpcstudy.phase_j.joint.inputs import JointFits, JointInputs, split_crossing
from lpcstudy.phase_j.joint.policies import (
    false_trust,
    full_grid_weight,
    leaf_quantiles,
    quantile_triplet,
    realized_policy_horizon,
)
from lpcstudy.phase_j.joint.retention import horizon_score
from lpcstudy.phase_j.targets import MOMENTS

FULL_SYSTEM = "g(F-hat) + h(F-hat)"
REFERENCE_POLICY = "A2 + constant"
POLICY_METRICS = (
    "false_trust_realized",
    "false_trust_characteristic",
    "trusted_lt",
)
NOTES = (
    "A4 + KM leaf: characteristic horizon of the calibration A4 hybrid "
    "per pair (the dump has no per-draw calibration errors on 1..H_max)",
    "g(F-hat) on 1..H_max: linear in ln H between the five horizons, "
    "constant beyond them",
    "false trust: q_0.1 capped at H_max; censored paths never count",
)


@dataclass(frozen=True)
class Policy:
    """Hold one joint policy on the test states.

    ``weight`` is the analog weight at the evaluation horizons, ``weight_full``
    the weight on ``1..H_max``, and ``log_q01`` the 10% quantile of the
    predicted horizon (log steps).
    """

    weight: np.ndarray
    weight_full: np.ndarray
    log_q01: np.ndarray


@dataclass(frozen=True)
class HorizonModel:
    """Hold the horizon quantiles of one hybrid and their constant rival."""

    quantiles: np.ndarray
    constant: np.ndarray
    n_crossed: int
    n_capped: int


def c3_record(fits: JointFits) -> tuple[dict, dict[str, Crossing]]:
    """Return C3 and the crossing times whose counts the checks report."""
    inputs, data = fits.inputs, fits.inputs.data
    models = _horizon_models(fits)
    log_leaf_q01, leaf_record, leaf_cross = _leaf_horizon(inputs)
    policies = _joint_policies(fits, models, log_leaf_q01)
    per_state = {
        name: _policy_states(inputs, policy)
        for name, policy in policies.items()
    }
    a2_test = split_crossing(data, data.test, inputs.a2_full)
    g_test = split_crossing(data, data.test, policies[FULL_SYSTEM].weight_full)
    record = {
        "profile": "deployable",
        "policies": _policy_rows(fits, policies, per_state),
        "full_minus_comparator": _policy_contrasts(per_state, fits.index),
        "horizon_models": {
            "h_A2(F-hat)": _a2_model_row(fits, models["A2"], a2_test),
            "h_g(F-hat)": _horizon_model_row(
                fits, models["g"], (g_test.y, g_test.event)
            ),
        },
        "km_leaf": leaf_record,
        "notes": list(NOTES),
    }
    crossings = {
        "a2_train": inputs.a2_train,
        "g_train": fits.one.g_train,
        "a2_test": a2_test,
        "g_test": g_test,
        "calibration_a4": leaf_cross,
    }
    return record, crossings


def _horizon_models(fits: JointFits) -> dict[str, HorizonModel]:
    """Return the horizon models of the A2 hybrid and of the learned hybrid.

    Each constant rival has the quantiles of the training target.
    """
    cap = fits.inputs.data.log_h_max
    sources = {
        "A2": (fits.one.results, "hA2", fits.inputs.a2_train.y[:, 0]),
        "g": (fits.two, "hg", fits.one.g_train.y),
    }
    models = {}
    for name, (results, key, y_train) in sources.items():
        q, crossed, capped = quantile_triplet(
            [results[key, tau].pred for tau in TAUS], cap
        )
        constant = np.minimum(np.quantile(y_train, TAUS), cap)
        models[name] = HorizonModel(q, constant, crossed, capped)
    return models


def _leaf_horizon(inputs: JointInputs) -> tuple[np.ndarray, dict, Crossing]:
    """Return the A4 leaf quantile per test pair (log steps, capped).

    The quantile is the Kaplan-Meier 10% quantile of the characteristic
    horizon of the A4 hybrid over the calibration pairs of the leaf. The leaf
    record and the calibration crossing times come with it.
    """
    data, arrays = inputs.data, inputs.arrays
    calibration = {k: arrays[f"split/calibration/{k}"] for k in MOMENTS}
    # The formula of A4 is the separation formula.
    weight = separation_weight(arrays["split/calibration/profile_deployable"])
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
    return np.minimum(np.log(leaf_q), data.log_h_max), record, cross


def _joint_policies(
    fits: JointFits, models: dict[str, HorizonModel], log_leaf_q01: np.ndarray
) -> dict[str, Policy]:
    """Return the four policies of C3 (``docs/phase_j.md``)."""
    data = fits.inputs.data
    pairs = (len(data.test["T"]), data.n_draws)
    at_horizons = (*pairs, len(data.horizons))
    full_grid = (*pairs, data.h_max)
    a2 = fits.inputs.a2_full
    a2_weights = (
        np.broadcast_to(a2[data.horizons - 1], at_horizons),
        np.broadcast_to(a2, full_grid),
    )
    a4 = data.test["a4_weight"][:, :, :1]
    g = fits.one.weights["g", "deployable", "test"]
    return {
        REFERENCE_POLICY: Policy(
            *a2_weights, np.full(pairs, models["A2"].constant[0])
        ),
        "A2 + h(F-hat)": Policy(*a2_weights, models["A2"].quantiles[..., 0]),
        "A4 + KM leaf": Policy(
            np.broadcast_to(a4, at_horizons),
            np.broadcast_to(a4, full_grid),
            log_leaf_q01,
        ),
        FULL_SYSTEM: Policy(
            g,
            full_grid_weight(g, data.horizons, data.h_max),
            models["g"].quantiles[..., 0],
        ),
    }


def _policy_states(inputs: JointInputs, policy: Policy) -> dict:
    """Return the per-state trust metrics of one policy and their counts."""
    data = inputs.data
    durations, events = realized_policy_horizon(
        policy.weight_full,
        *(
            inputs.arrays[f"split/test/{k}"]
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
        "n_q_at_cap": int(np.sum(q01 >= data.log_h_max)),
        "share_realized_censored": float(np.mean(~events)),
        "share_characteristic_censored": float(np.mean(~cross.event)),
    }


def _policy_rows(
    fits: JointFits,
    policies: dict[str, Policy],
    per_state: dict[str, dict],
) -> dict[str, dict]:
    """Return the table rows of every policy, with the MSE ratio to A2."""
    scores = {
        name: _policy_scores(fits.inputs, policy)
        for name, policy in policies.items()
    }
    reference = scores[REFERENCE_POLICY]
    return {
        name: {
            "mse": _policy_mse(fits, scores[name], reference),
            **_trust_rows(states, fits.index),
        }
        for name, states in per_state.items()
    }


def _policy_scores(inputs: JointInputs, policy: Policy) -> list[AllocScore]:
    """Return the realized scores of a policy at each evaluation horizon."""
    return [
        horizon_score(
            inputs.data,
            cell,
            np.ascontiguousarray(policy.weight[..., cell.column]),
            realized=True,
        )
        for cell in inputs.targets
    ]


def _policy_mse(
    fits: JointFits, scores: list[AllocScore], references: list[AllocScore]
) -> dict[str, dict]:
    """Return the MSE of one policy and its ratio to A2, per horizon."""
    data = fits.inputs.data
    rows = {}
    for cell, score, ref in zip(fits.inputs.targets, scores, references):
        h = int(data.horizons[cell.column])
        rows[str(h)] = {
            "horizon": data.horizon_label(h),
            "mse": float(score.mse.mean()),
            "ratio_to_A2": estimates.ratio_row(
                score.mse,
                ref.mse,
                fits.index,
                SECONDARY_LEVEL,
                n_eff=estimates.guard_sizes(
                    cell.test.kappa, ref.subst - cell.test.v_star
                ),
            ),
            "n_pred_clipped": score.n_clipped,
        }
    return rows


def _trust_rows(states: dict, index: np.ndarray) -> dict:
    """Return the trust metrics of one policy, with their intervals."""
    row = {
        name: estimates.estimate_row(states[key], index)
        for name, key in (
            ("false_trust_realized", "false_trust_realized"),
            ("false_trust_characteristic", "false_trust_characteristic"),
            ("mean_trusted_lt", "trusted_lt"),
        )
    }
    counts = (
        "n_q_at_cap",
        "share_realized_censored",
        "share_characteristic_censored",
    )
    return {**row, **{key: states[key] for key in counts}}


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


def _a2_model_row(
    fits: JointFits, model: HorizonModel, cross: Crossing
) -> dict:
    """Score the horizon model of the A2 hybrid, with Harrell's C.

    The A2 weight is the same for each draw, so ``cross`` has one column.
    """
    event = cross.event[:, 0]
    row = _horizon_model_row(fits, model, (cross.y[:, 0], event))
    time = np.minimum(cross.T_c[:, 0], fits.inputs.data.h_max)
    row["c_index"] = harrell_c(time, event, model.quantiles[..., 1])[0]
    return row


def _horizon_model_row(
    fits: JointFits,
    model: HorizonModel,
    target: tuple[np.ndarray, np.ndarray],
) -> dict:
    """Score a horizon model on its own characteristic crossing time.

    ``target`` has the log horizon ``y`` and the event flag of each entry.
    """
    q = model.quantiles
    y, event = target
    pin = pinball(y, q[..., 1], 0.5)
    pin_constant = pinball(y, np.full(q.shape[:2], model.constant[1]), 0.5)
    return {
        "pinball": float(pin.mean()),
        "pinball_constant": float(pin_constant.mean()),
        "pinball_ratio_constant_over_model": estimates.ratio_row(
            pin_constant, pin, fits.index, SECONDARY_LEVEL
        ),
        "coverage": {
            f"{tau:g}": coverage(
                y, event, q[..., i], fits.inputs.data.log_h_max
            )
            for i, tau in enumerate(TAUS)
        },
        "n_crossed": model.n_crossed,
        "n_capped": model.n_capped,
    }
