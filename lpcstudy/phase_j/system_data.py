"""Read the arrays of one system from a state dump, and check them."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j.allocation_scores import CURVATURE_FLOOR, realized_score

# The dump of one system.
SPLIT_NAMES: tuple[str, str, str] = ("construction", "calibration", "test")
"""Names of the three splits of the dump."""


@dataclass
class SystemData:
    """Hold the arrays of the dump of one system that phase J reads.

    The training set is the construction split, then the calibration split,
    in the order of Q-N. Each array of ``train`` and ``test`` is per state.
    Full-grid moments are ``(n, H_max)``.

    Attributes
    ----------
    system, seed_id : str
        System name and development seed identifier.
    noise, theta : float
        Noise level ``rho`` and tolerance (fraction of sigma_x).
    steps_per_lt : int
        Steps in one Lyapunov time.
    horizons : np.ndarray
        Evaluation horizons (steps). ``ref_index`` is the index of ``H_ref``.
    n_draws, n_oracle : int
        Number of evaluation draws ``E`` and oracle draws of each state.
    half_sizes : tuple[int, int]
        Number of oracle draws in each half.
    train, test : dict[str, np.ndarray]
        Arrays of the training and test states.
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
        names = (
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

        def split(s: str, keys: Iterable[str]) -> dict[str, np.ndarray]:
            """Return the arrays ``keys`` of split ``s``."""
            return {k: arrays[f"split/{s}/{k}"] for k in keys}

        parts = [split(s, names) for s in SPLIT_NAMES[:2]]
        train = {k: np.concatenate([p[k] for p in parts]) for k in names}
        test = split("test", names)
        for key in (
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
        ):
            test[key] = arrays[f"split/test/{key}"]
        test["a5_weight_href"] = arrays["core/weight_href/A5"]
        for rule in ("A0", "A1", "A2", "A3", "A4", "A5"):
            test[f"state_mse/{rule}"] = arrays[f"core/state_mse/{rule}"]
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
            train=train,
            test=test,
        )

    def horizon_label(self, h: int) -> str:
        """Return a label in steps and Lyapunov times: ``"H=8 (0.27 LT)"``."""
        return f"H={h} ({h / self.steps_per_lt:.2f} LT)"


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
    e_c, e_p = t["cp_err"], t["plp_err"]
    weights = {
        "A0": np.ones_like(e_c),
        "A1": np.zeros_like(e_c),
        "A2": t["a2_weight"],
        "A3": t["a3_weight"],
        "A4": t["a4_weight"],
    }
    out = {}
    for rule, w in weights.items():
        stored = t[f"state_mse/{rule}"]
        mine = np.stack(
            [
                realized_score(w[:, :, h], e_c[:, :, h], e_p[:, :, h])
                for h in range(e_c.shape[2])
            ],
            axis=1,
        )
        out[rule] = float(np.max(np.abs(mine - stored) / np.abs(stored)))
    ref = data.ref_index
    a5 = realized_score(t["a5_weight_href"], e_c[:, :, ref], e_p[:, :, ref])
    stored = t["state_mse/A5"][:, ref]
    out["A5"] = float(np.max(np.abs(a5 - stored) / np.abs(stored)))
    return {
        "max_rel_diff": out,
        "within_1e-12": bool(all(v <= 1e-12 for v in out.values())),
    }


def qn_cross_check(
    data: SystemData, seed: int, n_resamples: int, block: int
) -> dict:
    """Recompute the Q-N ablation rows (b1) and (b2) from the dump.

    The function calls ``conditions.profile_ablation_block`` on the oracle
    profile. It uses the targets of Q-N: ``w*(H_ref)`` from the dumped split
    moments, with the arithmetic of ``oracle_weight``, and ``ln T`` from
    ``split/T``. It also uses the regressor and the resamples of Q-N. The
    generator ``make_rng(seed, system, "bootstrap", "Q-N")`` is new, and it
    repeats the stream of Q-N on purpose. Thus the rows compare with the
    leaves of the run.
    """
    # Import here: only this cross-check uses these names.
    from lpcstudy.sensitivity.ablation.conditions import profile_ablation_block
    from lpcstudy.sensitivity.ablation.readings import PROFILE_LEVEL

    col = int(data.horizons[data.ref_index]) - 1

    def targets(part: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return ``w*(H_ref)`` and ``ln T`` of each state of a split."""
        curv = (
            part["E_C"][:, col] + part["E_P"][:, col] - 2.0 * part["C"][:, col]
        )
        raw = (part["E_P"][:, col] - part["C"][:, col]) / np.maximum(
            curv, CURVATURE_FLOOR
        )
        return np.clip(raw, 0.0, 1.0), np.log(part["T"])

    w_train, t_train = targets(data.train)
    w_test, t_test = targets(data.test)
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
        horizon_cap=float(np.log(data.h_max)),
    )
