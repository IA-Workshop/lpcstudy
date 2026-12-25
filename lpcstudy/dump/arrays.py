"""Select the arrays of a run that the state dump keeps."""

from __future__ import annotations

import dataclasses

import numpy as np

from lpc.blend.profile import deployable_profile
from lpc.blend.weight import oracle_weight
from lpcstudy.config import StudyConfig
from lpcstudy.data.build import SPLITS
from lpcstudy.evaluation.clipping import DRAW_COUNTERS, ENTRY_COUNTERS
from lpcstudy.evaluation.moments import EnsembleMoments

SCHEMA = "lpcstudy.states/3"
"""Schema version key (``meta/schema``).

A change of a key or a shape in docs/states_file.md changes the version.
"""

V4_MULTIPLES: tuple[int, ...] = (2, 4)
"""Horizons of the V4 arrays after ``H_ref``, in Lyapunov times.

``H_ref`` itself is the first column.
"""

HALF_NAMES: tuple[tuple[str, str], ...] = (
    ("sq_cp", "E_C"),
    ("sq_plp", "E_P"),
    ("cross", "C"),
)
"""Pairs of a key stem of ``ensemble_moments(half_out=...)`` and a dump name.
"""


def clean(name: str, value: object) -> np.ndarray:
    """Return a copy of ``value`` as a dump array.

    The result is float64, int64, bool or a unicode string. A signed integer
    becomes int64. The function refuses all other dtypes and does not
    convert them, so no value changes silently. A write to the copy never
    changes the study array. ``name`` is the key, for the error message.

    Raises
    ------
    TypeError
        If the dtype is a different one, for example float32 or object.
    """
    array = np.array(value, copy=True)
    kind = array.dtype.kind
    if kind == "f" and array.dtype.itemsize == 8 or kind in "bU":
        return array
    if kind == "i":
        return array.astype(np.int64)
    raise TypeError(
        f"dump array {name!r} has dtype {array.dtype}; "
        "need float64, int, bool or str"
    )


def meta_arrays(core, rules, cfg: StudyConfig) -> dict[str, object]:
    """Return the ``meta/`` group: the settings that a reader needs."""
    return {
        "meta/schema": SCHEMA,
        "meta/system": core.system,
        "meta/seed_id": cfg.seed_id,
        "meta/preset": cfg.name,
        "meta/n_oracle_draws": cfg.n_oracle_draws,
        "meta/n_eval_draws": cfg.n_eval_draws,
        "meta/steps_per_lyapunov": cfg.steps_per_lyapunov,
        "meta/reference_horizon": cfg.reference_horizon,
        "meta/draw_counters": np.array(DRAW_COUNTERS),
        "meta/clip_entry_names": np.array(ENTRY_COUNTERS),
        "meta/horizons_full": np.asarray(core.horizons),
        "meta/allocator_grid": rules.predictor.grid,
        "meta/allocator_draws": cfg.allocator_draws,
        "meta/core_noise": float(core.noise),
        "meta/horizon_threshold": float(cfg.primary_threshold),
        "meta/n_test_sweep": cfg.n_test_sweep,
    }


def core_arrays(
    core, rules, halves: dict[str, np.ndarray], cfg: StudyConfig
) -> dict[str, object]:
    """Return the ``core/`` arrays that no rule weight enters."""
    test = core.splits["test"]
    m, oracles = test.moments, core.oracles["test"]
    ref = cfg.reference_horizon
    return {
        "core/horizons": np.array(cfg.eval_horizons),
        "core/ref_index": cfg.eval_horizons.index(ref),
        **_core_moments(m, halves, np.array(cfg.eval_horizons) - 1),
        "core/half_n_draws": halves["n_draws"],
        "core/eps_s": m.analog_seed,
        "core/delta": m.est_seed,
        "core/N": m.noise_sens,
        "core/nu": oracles.nu,
        "core/Lambda_bar": oracles.growth,
        "core/d": oracles.local_dim,
        "core/g_H_ref": oracles.gains[:, ref - 1],
        "core/oracle_state": oracles.handled,
        "core/R": test.evals.distance,
        **_core_profiles(core, rules, cfg),
    }


def _core_moments(
    moments: EnsembleMoments, halves: dict[str, np.ndarray], cols: np.ndarray
) -> dict[str, np.ndarray]:
    """Return the moments and weights, from all draws and from each half.

    ``cols`` holds the columns of the evaluation horizons.
    """
    out = {
        "core/abs_C": halves["abs_cross"][:, cols],
        "core/w_star": oracle_weight(moments)[:, cols],
    }
    for stem, name in HALF_NAMES:
        out[f"core/{name}"] = getattr(moments, stem)[:, cols]
    for tag in ("A", "B"):
        fields = {stem: halves[f"{stem}_{tag}"] for stem, _ in HALF_NAMES}
        for stem, name in HALF_NAMES:
            out[f"core/{name}_{tag}"] = fields[stem][:, cols]
        half = dataclasses.replace(moments, **fields)
        out[f"core/w_star_{tag}"] = oracle_weight(half)[:, cols]
    return out


def _core_profiles(core, rules, cfg: StudyConfig) -> dict[str, np.ndarray]:
    """Return the deployable profile, and the A5 tree leaf of each draw."""
    tree = rules.regimes[rules.chosen_regimes].tree
    test, calibration = (
        deployable_profile(
            core.splits[split].evals,
            rules.proxies,
            core.noise,
            cfg.steps_per_lyapunov,
        )
        for split in ("test", "calibration")
    )
    return {
        "core/profile": test,
        "core/a5_leaf": _leaf_ids(tree, test),
        "core/a5_leaf_calibration": _leaf_ids(tree, calibration),
    }


def _leaf_ids(tree, profile: np.ndarray) -> np.ndarray:
    """Return the A5 tree leaf of every (state, draw) pair of a profile."""
    flat = profile.reshape(-1, profile.shape[-1])
    return tree.apply(flat).reshape(profile.shape[:2])


def rule_arrays(
    core, weights: dict[str, np.ndarray], scores: dict, cfg: StudyConfig
) -> dict[str, np.ndarray]:
    """Return the rule weights at ``H_ref`` and the per-state MSE per rule.

    Raises
    ------
    ValueError
        If the MSE of a rule at ``H_ref`` differs from the score that the
        verdicts use.
    """
    ev = core.splits["test"].evals
    cols = np.array(cfg.eval_horizons) - 1
    ref_index = cfg.eval_horizons.index(cfg.reference_horizon)
    out = {
        f"core/weight_href/{rule}": weights[rule][
            :, :, cfg.reference_horizon - 1
        ]
        for rule in ("A2", "A3", "A4", "A5")
    }
    for rule, w in weights.items():
        err = w * ev.cp_err + (1 - w) * ev.plp_err  # as in score_rules
        sq = err**2
        mse = np.stack([sq[:, :, c].mean(axis=1) for c in cols], axis=1)
        if not np.array_equal(
            mse[:, ref_index], scores[rule].state_mse_ref, equal_nan=True
        ):
            raise ValueError(
                f"state_mse of {rule} at H_ref differs from the score the "
                "verdicts use: a defect of the dump, not a tolerance"
            )
        out[f"core/state_mse/{rule}"] = mse
    return out


def record_arrays(core) -> dict[str, object]:
    """Return the ``handling/`` and ``lm/`` groups of the core cell.

    All three splits are present, because the cell record of the run pools
    them.
    """
    out: dict[str, object] = {}
    for split in SPLITS:
        part = core.splits[split]
        for kind, source in (("oracle", part.moments), ("eval", part.evals)):
            out[f"handling/{split}/{kind}_handled"] = source.handled
            out[f"handling/{split}/{kind}_clip_entries"] = [
                source.clip_entries[name] for name in ENTRY_COUNTERS
            ]
            for name in ("residual", "accepted", "late"):
                out[f"lm/{split}/{kind}_{name}"] = getattr(source, f"lm_{name}")
    return out


def sweep_arrays(
    cell, halves: dict[str, np.ndarray], ref: int
) -> dict[str, object]:
    """Return the ``sweep/`` arrays of one cell at the reference horizon."""
    m = cell.splits["test"].moments
    n_rows, col = len(m.sq_cp), m.at(ref)
    half_col = int(np.nonzero(np.asarray(halves["horizons"]) == ref)[0][0])
    group = f"sweep/rho={float(cell.noise):g}|n_lib={int(cell.library_size)}"
    out: dict[str, object] = {
        f"{group}/w_star_href": oracle_weight(m)[:, col],
        f"{group}/err_corr_href": m.err_corr[:, col],
        f"{group}/abs_C": halves["abs_cross"][:n_rows, half_col],
        f"{group}/half_n_draws": halves["n_draws"],
    }
    for stem, name in HALF_NAMES:
        out[f"{group}/{name}"] = getattr(m, stem)[:, col]
        for tag in ("A", "B"):
            out[f"{group}/{name}_{tag}"] = halves[f"{stem}_{tag}"][
                :n_rows, half_col
            ]
    return out


def v4_arrays(cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return the horizons of the V4 arrays and of their extra forecast.

    The V4 horizons are ``H_ref``, 2 Lyapunov times and 4 Lyapunov times.
    The extra forecast covers the last two.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        All three horizons, then the extra two (steps).
    """
    extra = np.array(
        [int(round(k * cfg.steps_per_lyapunov)) for k in V4_MULTIPLES]
    )
    return np.concatenate([[cfg.reference_horizon], extra]), extra


def entry_names() -> np.ndarray:
    """Return the names of the clip-entry totals as a string array.

    The names are those of ``ENTRY_COUNTERS``.
    """
    return np.array(ENTRY_COUNTERS)
