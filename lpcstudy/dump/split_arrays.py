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
from lpcstudy.records import oracle_profile


def split_arrays(
    core,
    rules,
    weights: dict[str, np.ndarray],
    cfg: StudyConfig,
    halves: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return the ``split/`` group of schema /3.

    Each array is a copy of a value that the run computed, or a pure
    function of such arrays. The function draws no random number and
    writes nothing back.

    Parameters
    ----------
    core : Cell
        The core cell (all three splits on ``1..H_max``, with evaluation
        draws).
    rules : FittedRules
        The rules fitted on the core cell. Their seed proxies give the
        deployable profile.
    weights : dict[str, np.ndarray]
        Rule weights of the test split, shape ``(n, E, H_max)``
        (dimensionless).
    cfg : StudyConfig
        Configuration.
    halves : dict[str, np.ndarray]
        The half-draw moments of the test split of the core cell, as
        ``record_halves`` stored them.

    Returns
    -------
    dict[str, np.ndarray]
        The arrays, with the keys ``split/<split>/<name>`` of the module
        docstring. They have not yet gone through ``clean``.

    Raises
    ------
    ValueError
        If the core horizons or the horizons of ``halves`` are not
        ``1..H_max``, or if the construction split kept no per-draw arrays
        for A3. Also if the horizon of ``characteristic_horizon`` differs
        from ``state_horizon_target``: a defect of the dump, not a
        tolerance.
    """
    horizons = np.asarray(core.horizons)
    if not np.array_equal(horizons, np.arange(1, cfg.horizon_max + 1)):
        raise ValueError("the core horizons are not 1..H_max")
    ctx = core.ctx
    lt = cfg.steps_per_lyapunov
    theta = cfg.primary_threshold
    out: dict[str, np.ndarray] = {}
    for split in SPLITS:
        part = core.splits[split]
        m, ev, oracles = part.moments, part.evals, core.oracles[split]
        group = f"split/{split}"
        times = np.asarray(ctx.split_indices[split])
        out[f"{group}/state_index"] = times
        out[f"{group}/delay_clean"] = delay_vectors(
            ctx.eval_clean, times, ctx.delay, ctx.embed_dim
        )
        out[f"{group}/delay_eval"] = ev.inputs
        out[f"{group}/E_C"] = m.sq_cp
        out[f"{group}/E_P"] = m.sq_plp
        out[f"{group}/C"] = m.cross
        out[f"{group}/eps_s"] = m.analog_seed
        out[f"{group}/delta"] = m.est_seed
        out[f"{group}/N"] = m.noise_sens
        out[f"{group}/Lambda_bar"] = oracles.growth
        out[f"{group}/profile_oracle"] = oracle_profile(core, split, cfg)
        out[f"{group}/profile_deployable"] = deployable_profile(
            ev, rules.proxies, core.noise, lt
        )
        target = state_horizon_target(m, core.noise, theta)
        first, event = characteristic_horizon(
            hybrid_mse(m, oracle_weight(m)), m.horizons, core.noise, theta
        )
        if not np.array_equal(first, target):
            raise ValueError(
                f"split {split}: characteristic_horizon differs from "
                "state_horizon_target, a defect of the dump"
            )
        out[f"{group}/T"] = target
        out[f"{group}/T_censored"] = ~event
    cols = np.array(cfg.eval_horizons) - 1
    for split in ("test", "calibration"):
        ev = core.splits[split].evals
        out[f"split/{split}/cp_err"] = ev.cp_err[:, :, cols]
        out[f"split/{split}/plp_err"] = ev.plp_err[:, :, cols]
    test = core.splits["test"].evals
    out["split/test/cp_err_full"] = test.cp_err
    out["split/test/plp_err_full"] = test.plp_err
    out["split/test/verify_noise"] = test.verify_noise
    for rule in ("A2", "A3", "A4"):
        out[f"split/test/{rule.lower()}_weight"] = weights[rule][:, :, cols]
    if not np.array_equal(np.asarray(halves["horizons"]), horizons):
        raise ValueError("the half-draw moments are not on 1..H_max")
    for stem, name in HALF_NAMES:
        for tag in ("A", "B"):
            out[f"split/test/{name}_{tag}"] = halves[f"{stem}_{tag}"]
    kept = core.splits["construction"].moments.kept
    if not all(k in kept for k in ("inputs", "cp_err", "plp_err")):
        raise ValueError(
            "the construction split kept no per-draw arrays for A3"
        )
    for name in ("inputs", "cp_err", "plp_err"):
        out[f"split/construction/a3_train/{name}"] = kept[name]
    return out
