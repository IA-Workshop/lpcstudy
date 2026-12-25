"""Read the arrays of one system from a state dump, and check them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j.allocation_scores import (
    allocation_targets,
    realized_score,
)
from lpcstudy.sensitivity.ablation.conditions import profile_ablation_block
from lpcstudy.sensitivity.ablation.readings import PROFILE_LEVEL

# The dump of one system.
SPLIT_NAMES: tuple[str, str, str] = ("construction", "calibration", "test")
"""Names of the three splits of the dump."""
STATE_ARRAYS: tuple[str, ...] = (
    "state_index",
    "delay_clean",
    "delay_eval",
    "E_C",
    "E_P",
    "C",
    "profile_oracle",
    "profile_deployable",
    "T",
    "T_censored",
)
"""Arrays that phase J reads from each split."""
TEST_ARRAYS: tuple[str, ...] = (
    "cp_err",
    "plp_err",
    "a2_weight",
    "a3_weight",
    "a4_weight",
    "E_C_A",
    "E_P_A",
    "C_A",
    "E_C_B",
    "E_P_B",
    "C_B",
)
"""Arrays that phase J reads from the test split alone.

The suffixes ``_A`` and ``_B`` are the two halves of the oracle draws.
"""


@dataclass
class SystemData:
    """Hold the arrays of the dump of one system that phase J reads.

    The training set is the construction split, then the calibration split,
    in the order of Q-N. Each array of ``train`` and ``test`` is per state.
    Full-grid moments are ``(n, H_max)``. ``ref_index`` is the index of
    ``H_ref`` in ``horizons``.

    Attributes
    ----------
    noise, theta : float
        Noise level ``rho`` and tolerance (fraction of sigma_x).
    horizons : np.ndarray
        Evaluation horizons (steps).
    n_draws, n_oracle : int
        Number of evaluation draws ``E`` and oracle draws of each state.
    half_sizes : tuple[int, int]
        Number of oracle draws in each half.
    """

    system: str
    seed_id: str
    noise: float
    theta: float
    steps_per_lt: int
    horizons: np.ndarray
    ref_index: int
    n_draws: int
    n_oracle: int
    half_sizes: tuple[int, int]
    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]

    @property
    def h_max(self) -> int:
        """Return the cutoff ``H_max`` of the full grid (steps)."""
        return int(self.train["E_C"].shape[1])

    @property
    def log_h_max(self) -> float:
        """Return ``ln H_max``, the cap on a log horizon (log steps)."""
        return float(np.log(self.h_max))

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> SystemData:
        """Build the data from a loaded ``states/<system>.npz`` of schema /3.

        Raises
        ------
        ValueError
            If the schema is not /3, or the ``split/`` group is missing.
        """
        schema = str(arrays.get("meta/schema", ""))
        if schema != "lpcstudy.states/3" or "split/test/cp_err" not in arrays:
            raise ValueError(
                f"need a schema /3 dump with split/ (got {schema!r})"
            )
        halves = arrays["core/half_n_draws"]
        return cls(
            system=str(arrays["meta/system"]),
            seed_id=str(arrays["meta/seed_id"]),
            noise=float(arrays["meta/core_noise"]),
            theta=float(arrays["meta/horizon_threshold"]),
            steps_per_lt=int(arrays["meta/steps_per_lyapunov"]),
            horizons=np.asarray(arrays["core/horizons"]),
            ref_index=int(arrays["core/ref_index"]),
            n_draws=int(arrays["meta/n_eval_draws"]),
            n_oracle=int(arrays["meta/n_oracle_draws"]),
            half_sizes=(int(halves[0]), int(halves[1])),
            train=_train_arrays(arrays),
            test=_test_arrays(arrays),
        )

    def horizon_label(self, h: int) -> str:
        """Return a label in steps and Lyapunov times: ``"H=8 (0.27 LT)"``."""
        return f"H={h} ({h / self.steps_per_lt:.2f} LT)"


def _train_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the arrays of the training states, both splits joined."""
    return {
        k: np.concatenate([arrays[f"split/{s}/{k}"] for s in SPLIT_NAMES[:2]])
        for k in STATE_ARRAYS
    }


def _test_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the arrays of the test states, with the stored rules."""
    test = {k: arrays[f"split/test/{k}"] for k in (*STATE_ARRAYS, *TEST_ARRAYS)}
    test["a5_weight_href"] = arrays["core/weight_href/A5"]
    for rule in ("A0", "A1", "A2", "A3", "A4", "A5"):
        test[f"state_mse/{rule}"] = arrays[f"core/state_mse/{rule}"]
    return test


def check_stored_scores(data: SystemData) -> dict:
    """Recompute the stored scores of each state and compare them with the dump.

    :func:`realized_score` recomputes ``core/state_mse`` for A0 (weight 1), A1
    (weight 0), A2, A3 and A4 at each evaluation horizon, and for A5 at
    ``H_ref``. Output key: "f1_state_mse".

    Returns
    -------
    dict
        ``max_rel_diff``, the largest relative difference of each rule, and
        ``within_1e-12``, True if each difference is at most 1e-12.
    """
    t = data.test
    weights = {
        "A0": np.ones_like(t["cp_err"]),
        "A1": np.zeros_like(t["cp_err"]),
        "A2": t["a2_weight"],
        "A3": t["a3_weight"],
        "A4": t["a4_weight"],
    }
    out = {
        rule: _score_difference(t, rule, dict(enumerate(np.moveaxis(w, 2, 0))))
        for rule, w in weights.items()
    }
    out["A5"] = _score_difference(
        t, "A5", {data.ref_index: t["a5_weight_href"]}
    )
    return {
        "max_rel_diff": out,
        "within_1e-12": bool(all(v <= 1e-12 for v in out.values())),
    }


def _score_difference(
    test: dict[str, np.ndarray], rule: str, weights: dict[int, np.ndarray]
) -> float:
    """Return the largest relative difference of a rule from its stored score.

    ``weights`` maps the column of a horizon to the weights ``(n, E)``.
    """
    differences = []
    for column, weight in weights.items():
        stored = test[f"state_mse/{rule}"][:, column]
        score = realized_score(
            weight, test["cp_err"][:, :, column], test["plp_err"][:, :, column]
        )
        differences.append(np.max(np.abs(score - stored) / np.abs(stored)))
    return float(np.max(differences))


def qn_cross_check(
    data: SystemData, seed: int, n_resamples: int, block: int
) -> dict:
    """Recompute the Q-N ablation rows (b1) and (b2) from the dump.

    The function calls ``conditions.profile_ablation_block`` on the oracle
    profile, with the targets, the regressor and the resamples of Q-N. The
    generator ``make_rng(seed, system, "bootstrap", "Q-N")`` is new, and it
    repeats the stream of Q-N on purpose. Thus the rows compare with the
    leaves of the run.
    """
    step = int(data.horizons[data.ref_index]) - 1
    (w_train, t_train), (w_test, t_test) = (
        _qn_targets(split, step) for split in (data.train, data.test)
    )
    return profile_ablation_block(
        data.train["profile_oracle"],
        data.test["profile_oracle"],
        w_train,
        w_test,
        t_train,
        t_test,
        seed=seed,
        n_resamples=n_resamples,
        block=block,
        boot_seed=make_rng(seed, data.system, "bootstrap", "Q-N"),
        level=PROFILE_LEVEL,
        horizon_cap=data.log_h_max,
    )


def _qn_targets(
    split: dict[str, np.ndarray], step: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the targets of Q-N: ``w*`` at one step, and ``ln T``."""
    target = allocation_targets(
        *(split[k][:, step] for k in ("E_C", "E_P", "C"))
    )
    return target.w_star, np.log(split["T"])
