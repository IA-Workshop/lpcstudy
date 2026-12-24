"""List the models that phase J fits for one system."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.allocation_scores import Allocation
from lpcstudy.phase_j.horizon_scores import Crossing
from lpcstudy.phase_j.learner import FitJob, PAIRS
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.sensitivity.ablation.conditions import (
    CONDITIONS,
    SUBSETS,
    subset_key,
)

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


# Model inputs and fit jobs.
PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two profiles: oracle (moment form) and deployable (realized score)."""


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


def loss_arrays(target: Allocation) -> dict[str, np.ndarray]:
    """Return the auxiliary arrays of the allocation losses."""
    return {"kappa": target.kappa, "u": target.u, "w_star": target.w_star}


def allocation_jobs(
    data: SystemData, column: int, kind: str, train: Allocation
) -> dict[str, FitJob]:
    """Return the allocation fits of one horizon and profile, for A and D.

    For each input set, the jobs are ``A/<set>`` and ``W/<set>``. Both fit
    ``u``. ``A/<set>`` has the weight ``kappa / mean kappa`` and the loss
    ``kappa_excess``. ``W/<set>`` has unit weights and ``unit_excess``. The
    deployable profile adds the four swap hybrids ``A/swap-<X>`` for D.
    """
    order = data.train["state_index"]
    weight = train.kappa / train.kappa.mean()
    everywhere = np.ones(len(train.u), bool)
    jobs = {}
    sets = input_sets(data, kind, "train")
    tests = input_sets(data, kind, "test")
    if kind == "deployable":
        for j, name in enumerate(CONDITIONS):
            sets[f"swap-{name}"] = swap_inputs(data, j, "train")
            tests[f"swap-{name}"] = swap_inputs(data, j, "test")
    for name, x in sets.items():
        jobs[f"A/{name}"] = FitJob(
            "regression",
            x,
            train.u,
            weight,
            everywhere,
            order,
            tests[name],
            "kappa_excess",
            loss_arrays(train),
        )
        if not name.startswith("swap"):
            jobs[f"W/{name}"] = FitJob(
                "regression",
                x,
                train.u,
                None,
                everywhere,
                order,
                tests[name],
                "unit_excess",
                loss_arrays(train),
            )
    return jobs


def logit_where(u: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return ``logit u`` on the rows, and 0 elsewhere (``u = 0.5`` there)."""
    inner = np.where(rows, u, 0.5)
    return np.log(inner / (1.0 - inner))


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


def pair_jobs(base: FitJob, full: bool = True) -> dict[str, FitJob]:
    """Return the B variants of a base job: additive, six pairs, and full.

    The full variant is left out if ``full`` is False. Only the full variant
    keeps ``h2_sample``.
    """
    out = {}
    for name, cst in pair_constraints().items():
        if name == "full" and not full:
            continue
        job = FitJob(**{**base.__dict__, "cst": cst})
        if name != "full":
            job.h2_sample = None
        out[name] = job
    return out


def interaction_parts(
    data: SystemData,
    column: int,
    kind: str,
    train: Allocation,
    test: Allocation,
) -> dict[str, tuple[FitJob, np.ndarray, str]]:
    """Return the base jobs of B for allocation.

    The result maps each part to (job, test mask, loss):

    * ``logit``: logit ``u`` on interior states, with the squared loss.
    * ``zero``: ``1{w* = 0}``, with the log loss.
    * ``one``: ``1{w* = 1}``, only if its test share is above 5%.
    * ``decision``: kappa-weighted ``u``. On this scale, R x O is expected to
      interact through the link alone, not through a mechanism.
    """
    order = data.train["state_index"]
    x = profile_inputs(data, kind, "train")
    x_test = profile_inputs(data, kind, "test")
    interior = (train.u > 0.0) & (train.u < INTERIOR_LIMIT)
    interior_test = (test.u > 0.0) & (test.u < INTERIOR_LIMIT)
    everywhere = np.ones(len(train.u), bool)
    sample = x_test[
        np.linspace(
            0, len(x_test) - 1, min(INTERACTION_SAMPLE, len(x_test))
        ).astype(int),
        0,
        :,
    ]
    y_logit = logit_where(train.u, interior)
    parts = {
        "logit": (
            FitJob(
                "regression",
                x,
                y_logit,
                None,
                interior,
                order,
                x_test,
                "squared",
                {"y": y_logit},
                h2_sample=sample,
            ),
            interior_test,
            "squared",
        ),
    }
    for name, flag, flag_test in (
        ("zero", train.u <= 0.0, test.u <= 0.0),
        ("one", train.u >= INTERIOR_LIMIT, test.u >= INTERIOR_LIMIT),
    ):
        if name == "one" and flag_test.mean() <= INDICATOR_SHARE:
            continue
        y = flag.astype(float)
        parts[name] = (
            FitJob(
                "classifier",
                x,
                y,
                None,
                everywhere,
                order,
                x_test,
                "log_loss",
                {"y": y},
            ),
            np.ones(len(test.u), bool),
            "log_loss",
        )
    weight = train.kappa / train.kappa.mean()
    parts["decision"] = (
        FitJob(
            "regression",
            x,
            train.u,
            weight,
            everywhere,
            order,
            x_test,
            "kappa_excess",
            loss_arrays(train),
        ),
        np.ones(len(test.u), bool),
        "kappa_excess",
    )
    return parts


def horizon_jobs(
    data: SystemData, kind: str, crossing: Crossing
) -> dict[str, FitJob]:
    """Return the quantile fits ``Q<tau>/<set>`` of the horizon.

    Each input set has one fit for each level. The deployable profile adds
    the four swap hybrids.
    """
    order = data.train["state_index"]
    cap = float(np.log(data.h_max))
    everywhere = np.ones(len(crossing.y), bool)
    sets = input_sets(data, kind, "train")
    tests = input_sets(data, kind, "test")
    if kind == "deployable":
        for j, name in enumerate(CONDITIONS):
            sets[f"swap-{name}"] = swap_inputs(data, j, "train")
            tests[f"swap-{name}"] = swap_inputs(data, j, "test")
    jobs = {}
    for name, x in sets.items():
        for tau in TAUS:
            jobs[f"Q{tau:g}/{name}"] = FitJob(
                "quantile",
                x,
                crossing.y,
                None,
                everywhere,
                order,
                tests[name],
                "pinball",
                {"y": crossing.y},
                tau=tau,
                cap=cap,
            )
    return jobs


def horizon_pair_base(
    data: SystemData, kind: str, crossing: Crossing
) -> FitJob:
    """Return the base median model of B for the horizon, on the log scale."""
    x_test = profile_inputs(data, kind, "test")
    sample = x_test[
        np.linspace(
            0, len(x_test) - 1, min(INTERACTION_SAMPLE, len(x_test))
        ).astype(int),
        0,
        :,
    ]
    return FitJob(
        "quantile",
        profile_inputs(data, kind, "train"),
        crossing.y,
        None,
        np.ones(len(crossing.y), bool),
        data.train["state_index"],
        x_test,
        "pinball",
        {"y": crossing.y},
        tau=0.5,
        cap=float(np.log(data.h_max)),
        h2_sample=sample,
    )
