"""Select the arrays of one data split that the state dump keeps."""

from __future__ import annotations

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import state_horizon_target
from lpc.blend.weight import hybrid_mse, oracle_weight
from lpc.horizon.crossing import characteristic_horizon
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.config import StudyConfig
from lpcstudy.data.build import SPLITS
from lpcstudy.dump.arrays import HALF_NAMES
from lpcstudy.records import Cell, FittedRules, oracle_profile


def split_arrays(
    core: Cell,
    rules: FittedRules,
    weights: dict[str, np.ndarray],
    cfg: StudyConfig,
    halves: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return the ``split/`` group of docs/states_file.md.

    Each array is a copy of a value that the run computed, or a pure
    function of such arrays. The function draws no random number and writes
    nothing back. ``weights`` holds the rule weights of the test split, and
    ``halves`` its half-draw moments from ``record_halves``. The arrays have
    not yet gone through ``clean``.

    Raises
    ------
    ValueError
        If the horizons of the core cell or of ``halves`` are not
        ``1..H_max``, or if the construction split kept no arrays for A3.
        Also if two ways to compute the horizon of a state differ.
    """
    horizons = np.asarray(core.horizons)
    if not np.array_equal(horizons, np.arange(1, cfg.horizon_max + 1)):
        raise ValueError("the core horizons are not 1..H_max")
    out: dict[str, np.ndarray] = {}
    for split in SPLITS:
        out.update(_input_arrays(core, split))
        out.update(_moment_arrays(core, split))
        out.update(_profile_arrays(core, rules, split, cfg))
        out.update(_horizon_arrays(core, split, cfg.primary_threshold))
    out.update(_error_arrays(core, cfg))
    out.update(_weight_arrays(weights, cfg))
    out.update(_half_arrays(halves, horizons))
    out.update(_training_arrays(core))
    return out


def _input_arrays(core: Cell, split: str) -> dict[str, np.ndarray]:
    """Return the time index and the delay vectors of each state."""
    ctx = core.ctx
    times = np.asarray(ctx.split_indices[split])
    return {
        f"split/{split}/state_index": times,
        f"split/{split}/delay_clean": delay_vectors(
            ctx.eval_clean, times, ctx.delay, ctx.embed_dim
        ),
        f"split/{split}/delay_eval": core.splits[split].evals.inputs,
    }


def _moment_arrays(core: Cell, split: str) -> dict[str, np.ndarray]:
    """Return the oracle moments and the four conditions of each state."""
    m = core.splits[split].moments
    return {
        f"split/{split}/E_C": m.sq_cp,
        f"split/{split}/E_P": m.sq_plp,
        f"split/{split}/C": m.cross,
        f"split/{split}/eps_s": m.analog_seed,
        f"split/{split}/delta": m.est_seed,
        f"split/{split}/N": m.noise_sens,
        f"split/{split}/Lambda_bar": core.oracles[split].growth,
    }


def _profile_arrays(
    core: Cell, rules: FittedRules, split: str, cfg: StudyConfig
) -> dict[str, np.ndarray]:
    """Return the oracle profile and the deployable profile of each state."""
    return {
        f"split/{split}/profile_oracle": oracle_profile(core, split, cfg),
        f"split/{split}/profile_deployable": deployable_profile(
            core.splits[split].evals,
            rules.proxies,
            core.noise,
            cfg.steps_per_lyapunov,
        ),
    }


def _horizon_arrays(
    core: Cell, split: str, threshold: float
) -> dict[str, np.ndarray]:
    """Return the characteristic horizon of each state, and if it is censored.

    Raises
    ------
    ValueError
        If ``characteristic_horizon`` and ``state_horizon_target`` differ.
        That is a defect of the dump, not a tolerance.
    """
    m = core.splits[split].moments
    target = state_horizon_target(m, core.noise, threshold)
    first, event = characteristic_horizon(
        hybrid_mse(m, oracle_weight(m)), m.horizons, core.noise, threshold
    )
    if not np.array_equal(first, target):
        raise ValueError(
            f"split {split}: characteristic_horizon differs from "
            "state_horizon_target, a defect of the dump"
        )
    return {f"split/{split}/T": target, f"split/{split}/T_censored": ~event}


def _error_arrays(core: Cell, cfg: StudyConfig) -> dict[str, np.ndarray]:
    """Return the error of each evaluation draw, and its verification noise."""
    cols = np.array(cfg.eval_horizons) - 1
    out = {}
    for split in ("test", "calibration"):
        evals = core.splits[split].evals
        out[f"split/{split}/cp_err"] = evals.cp_err[:, :, cols]
        out[f"split/{split}/plp_err"] = evals.plp_err[:, :, cols]
    test = core.splits["test"].evals
    return {
        **out,
        "split/test/cp_err_full": test.cp_err,
        "split/test/plp_err_full": test.plp_err,
        "split/test/verify_noise": test.verify_noise,
    }


def _weight_arrays(
    weights: dict[str, np.ndarray], cfg: StudyConfig
) -> dict[str, np.ndarray]:
    """Return the weights of A2, A3 and A4 at the evaluation horizons."""
    cols = np.array(cfg.eval_horizons) - 1
    return {
        f"split/test/{rule.lower()}_weight": weights[rule][:, :, cols]
        for rule in ("A2", "A3", "A4")
    }


def _half_arrays(
    halves: dict[str, np.ndarray], horizons: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the moments of the two halves of the oracle draws.

    Raises
    ------
    ValueError
        If the horizons of ``halves`` are not ``horizons``.
    """
    if not np.array_equal(np.asarray(halves["horizons"]), horizons):
        raise ValueError("the half-draw moments are not on 1..H_max")
    return {
        f"split/test/{name}_{tag}": halves[f"{stem}_{tag}"]
        for stem, name in HALF_NAMES
        for tag in ("A", "B")
    }


def _training_arrays(core: Cell) -> dict[str, np.ndarray]:
    """Return the inputs and the errors on which rule A3 was trained.

    Raises
    ------
    ValueError
        If the construction split did not keep them.
    """
    names = ("inputs", "cp_err", "plp_err")
    kept = core.splits["construction"].moments.kept
    if not all(name in kept for name in names):
        raise ValueError(
            "the construction split kept no per-draw arrays for A3"
        )
    return {f"split/construction/a3_train/{n}": kept[n] for n in names}
