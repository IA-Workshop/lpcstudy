"""List the models that phase J fits for one system."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from lpcstudy.phase_j.allocation_scores import Allocation
from lpcstudy.phase_j.horizon_scores import Crossing
from lpcstudy.phase_j.learner import FitJob, PAIRS
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import HorizonTargets
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    subset_key,
)

PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two profiles: oracle (moment form) and deployable (realized score)."""
TAUS: tuple[float, float, float] = (0.1, 0.5, 0.9)
"""Quantile levels of the horizon models (dimensionless)."""
INDICATOR_SHARE: float = 0.05
"""B fits the ``w* = 1`` part only if its share of the test states is
above this (dimensionless).
"""
INTERACTION_SAMPLE: int = 200
"""Number of evenly spaced test states for Friedman's H^2."""
INTERIOR_LIMIT: float = 1.0
"""Smallest ``u`` of the ``w* = 1`` part (dimensionless).

A state with ``u <= 0`` is in the ``w* = 0`` part.
"""


def allocation_jobs(
    data: SystemData, kind: str, train: Allocation
) -> dict[str, FitJob]:
    """Return the allocation fits of one horizon and profile, for A and D.

    Each input set has the jobs ``A/<set>`` (loss ``L_A``) and ``W/<set>``
    (loss ``L_w``). The swap hybrids have ``A/swap-<X>`` only.
    """
    jobs = {}
    for name, inputs in _model_inputs(data, kind).items():
        jobs[f"A/{name}"] = alloc_job(data, train, inputs)
        if not name.startswith("swap"):
            jobs[f"W/{name}"] = alloc_job(data, train, inputs, unit=True)
    return jobs


def horizon_jobs(
    data: SystemData, kind: str, crossing: Crossing
) -> dict[str, FitJob]:
    """Return the quantile fits ``Q<tau>/<set>`` of the horizon.

    Each input set has one fit for each level of ``TAUS``.
    """
    return {
        f"Q{tau:g}/{name}": quantile_job(data, crossing.y, inputs, tau)
        for name, inputs in _model_inputs(data, kind).items()
        for tau in TAUS
    }


def _model_inputs(
    data: SystemData, kind: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the training and test inputs of each model of A and D.

    The deployable profile adds the four swap hybrids ``swap-<X>`` of D.
    """
    train, test = (input_sets(data, kind, s) for s in ("train", "test"))
    inputs = {name: (x, test[name]) for name, x in train.items()}
    if kind == "deployable":
        for j, name in enumerate(CONDITIONS):
            inputs[f"swap-{name}"] = (
                swap_inputs(data, j, "train"),
                swap_inputs(data, j, "test"),
            )
    return inputs


def input_sets(
    data: SystemData, kind: str, split: str
) -> dict[str, np.ndarray]:
    """Return each learned input set of a profile, keyed by name.

    The sets are the 15 non-empty subsets of conditions (by their letters),
    ``X`` (the delay vector) and ``X+F`` (the delay vector and the profile).
    """
    profile = profile_inputs(data, kind, split)
    delay = delay_inputs(data, kind, split)
    sets = {subset_key(s): profile[..., list(s)] for s in SUBSETS[1:]}
    sets["X"] = delay
    sets["X+F"] = np.concatenate(
        [delay, np.broadcast_to(profile, (*delay.shape[:2], 4))], axis=-1
    )
    return sets


def profile_inputs(data: SystemData, kind: str, split: str) -> np.ndarray:
    """Return the profile ``(n, r, 4)`` of a split (oracle: ``r = 1``)."""
    part = data.train if split == "train" else data.test
    if kind == "oracle":
        return part["profile_oracle"][:, None, :]
    return part["profile_deployable"]


def delay_inputs(data: SystemData, kind: str, split: str) -> np.ndarray:
    """Return the delay vector ``X_t`` ``(n, r, D)``, clean or noisy."""
    part = data.train if split == "train" else data.test
    if kind == "oracle":
        return part["delay_clean"][:, None, :]
    return part["delay_eval"]


def swap_inputs(data: SystemData, column: int, split: str) -> np.ndarray:
    """Return the oracle profile with one coordinate replaced by its estimate.

    The result has one row for each draw ``(n, E, 4)``.
    """
    oracle = profile_inputs(data, "oracle", split)
    deployable = profile_inputs(data, "deployable", split)
    out = np.repeat(oracle, deployable.shape[1], axis=1)
    out[..., column] = deployable[..., column]
    return out


def alloc_job(
    data: SystemData,
    target: Allocation,
    inputs: tuple[np.ndarray, np.ndarray],
    *,
    unit: bool = False,
) -> FitJob:
    """Return the job that fits the minimizer ``u`` for one input set.

    The sample weight is ``kappa / mean kappa``, and the loss is ``L_A``
    (``kappa_excess``). With ``unit``, the weights are 1 and the loss is
    ``L_w`` (``unit_excess``).

    Parameters
    ----------
    data : SystemData
        Dump of the system.
    target : Allocation
        Allocation targets of the training states.
    inputs : tuple[np.ndarray, np.ndarray]
        Model inputs of the training and test states.
    unit : bool, optional
        True for the unit-weight fit.
    """
    return FitJob(
        "regression",
        inputs[0],
        target.u,
        None if unit else target.kappa / target.kappa.mean(),
        np.ones(len(target.u), bool),
        data.train["state_index"],
        inputs[1],
        "unit_excess" if unit else "kappa_excess",
        loss_arrays(target),
    )


def quantile_job(
    data: SystemData,
    y: np.ndarray,
    inputs: tuple[np.ndarray, np.ndarray],
    tau: float,
) -> FitJob:
    """Return the job that fits one quantile of a log horizon.

    Parameters
    ----------
    data : SystemData
        Dump of the system.
    y : np.ndarray
        Target for each training state, or for each of its rows (log steps).
    inputs : tuple[np.ndarray, np.ndarray]
        Model inputs of the training and test states.
    tau : float
        Quantile level (dimensionless).
    """
    return FitJob(
        "quantile",
        inputs[0],
        y,
        None,
        np.ones(len(y), bool),
        data.train["state_index"],
        inputs[1],
        "pinball",
        {"y": y},
        tau=tau,
        cap=data.log_h_max,
    )


def loss_arrays(target: Allocation) -> dict[str, np.ndarray]:
    """Return the auxiliary arrays of the allocation losses."""
    return {"kappa": target.kappa, "u": target.u, "w_star": target.w_star}


def pair_jobs(base: FitJob, full: bool = True) -> dict[str, FitJob]:
    """Return the B variants of a base job: additive, six pairs, and full.

    The full variant is left out if ``full`` is False. Only the full variant
    keeps ``h2_sample``.
    """
    return {
        name: replace(
            base, cst=cst, h2_sample=base.h2_sample if name == "full" else None
        )
        for name, cst in pair_constraints().items()
        if full or name != "full"
    }


def pair_constraints() -> dict[str, list[list[int]] | None]:
    """Return the ``interaction_cst`` of B: additive, each pair, and none.

    Key "full" has no constraint.
    """
    out: dict[str, list[list[int]] | None] = {
        "add": [[0], [1], [2], [3]],
    }
    for j, k in PAIRS:
        rest = [[c] for c in range(4) if c not in (j, k)]
        out[CONDITIONS[j] + CONDITIONS[k]] = [[j, k], *rest]
    out["full"] = None
    return out


@dataclass(frozen=True)
class PairPart:
    """Hold one part of the interaction test of the allocation (B).

    Attributes
    ----------
    job : FitJob
        Base job of the part. :func:`pair_jobs` gives its variants.
    aux : dict[str, np.ndarray]
        Arrays of the loss ``job.loss`` for the test states.
    scale : str
        Description of the scale of the target, for the record.
    mask : np.ndarray or None
        Test states of the part. None selects each state.
    """

    job: FitJob
    aux: dict[str, np.ndarray]
    scale: str
    mask: np.ndarray | None = None


def interaction_parts(
    data: SystemData, kind: str, targets: HorizonTargets
) -> dict[str, PairPart]:
    """Return the parts of B for the allocation at one horizon.

    The part ``one`` exists only if its share of the test states is more than
    ``INDICATOR_SHARE``.
    """
    train, test = targets.train.u, targets.test.u
    at_one = test >= INTERIOR_LIMIT
    parts = {
        "logit": _logit_part(data, kind, targets),
        "zero": _indicator_part(data, kind, (train <= 0.0, test <= 0.0), "0"),
    }
    if at_one.mean() > INDICATOR_SHARE:
        parts["one"] = _indicator_part(
            data, kind, (train >= INTERIOR_LIMIT, at_one), "1"
        )
    parts["decision"] = _decision_part(data, kind, targets)
    return parts


def _logit_part(
    data: SystemData, kind: str, targets: HorizonTargets
) -> PairPart:
    """Return the primary part: logit ``u`` of the states with 0 < u < 1."""
    interior, interior_test = (
        (u > 0.0) & (u < INTERIOR_LIMIT)
        for u in (targets.train.u, targets.test.u)
    )
    y = logit_where(targets.train.u, interior)
    x_test = profile_inputs(data, kind, "test")
    job = FitJob(
        "regression",
        profile_inputs(data, kind, "train"),
        y,
        None,
        interior,
        data.train["state_index"],
        x_test,
        "squared",
        {"y": y},
        h2_sample=_spaced_sample(x_test),
    )
    return PairPart(
        job,
        {"y": logit_where(targets.test.u, interior_test)},
        "logit u, interior states (primary)",
        interior_test,
    )


def _indicator_part(
    data: SystemData,
    kind: str,
    flags: tuple[np.ndarray, np.ndarray],
    value: str,
) -> PairPart:
    """Return the part that fits ``1{w* = value}``, with the log loss.

    ``flags`` marks the training and test states with that best weight.
    """
    y, y_test = (flag.astype(float) for flag in flags)
    job = FitJob(
        "classifier",
        profile_inputs(data, kind, "train"),
        y,
        None,
        np.ones(len(y), bool),
        data.train["state_index"],
        profile_inputs(data, kind, "test"),
        "log_loss",
        {"y": y},
    )
    return PairPart(job, {"y": y_test}, f"log-odds of 1{{w* = {value}}}")


def _decision_part(
    data: SystemData, kind: str, targets: HorizonTargets
) -> PairPart:
    """Return the part on the scale of the decision: kappa-weighted ``u``.

    On this scale, R x O is expected to interact through the link alone, not
    through a mechanism.
    """
    inputs = tuple(profile_inputs(data, kind, s) for s in ("train", "test"))
    return PairPart(
        alloc_job(data, targets.train, inputs),
        loss_arrays(targets.test),
        "u scale, kappa-weighted (decision loss); R x O is expected "
        "here through the link, not a mechanism",
    )


def logit_where(u: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return ``logit u`` on the rows, and 0 elsewhere (``u = 0.5`` there)."""
    inner = np.where(rows, u, 0.5)
    return np.log(inner / (1.0 - inner))


def _spaced_sample(x: np.ndarray) -> np.ndarray:
    """Return the first row of evenly spaced states, for Friedman's H^2."""
    count = min(INTERACTION_SAMPLE, len(x))
    return x[np.linspace(0, len(x) - 1, count).astype(int), 0, :]


def horizon_pair_base(
    data: SystemData, kind: str, crossing: Crossing
) -> FitJob:
    """Return the base median model of B for the horizon, on the log scale."""
    inputs = tuple(profile_inputs(data, kind, s) for s in ("train", "test"))
    return replace(
        quantile_job(data, crossing.y, inputs, 0.5),
        h2_sample=_spaced_sample(inputs[1]),
    )
