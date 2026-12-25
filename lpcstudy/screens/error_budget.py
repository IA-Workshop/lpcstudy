"""Split the error of the physics forecast between its start and its equations.

This screen predicts both parts for each state from the local geometry, and
measures both in a controlled test. ``docs/screens.md`` gives the definitions,
the test and the rules, which were fixed before the first run.
"""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings
from lpc.alignment.kernels import check_device, make_kernels
from lpc.randomness import make_rng
from lpc.systems.spec import SystemSpec
from lpcstudy.data.context import SystemContext
from lpcstudy.screens.budget_geometry import make_budget
from lpcstudy.screens.budget_scores import mimic_share, score_case, score_exact
from lpcstudy.screens.tables import at_horizon, keep_horizons
from lpcstudy.screens.trial import (
    Trial,
    clean_queries,
    fit_queries,
    noisy_queries,
    set_trial,
)
from lpcstudy.screens.wrong_equations import (
    WRONG_SHARE,
    believed_systems,
    shift_parameters,
)


def screen_budget(
    ctx: SystemContext,
    seed: int,
    settings: ScreenSettings,
    split: str = "test",
    share: float = WRONG_SHARE,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Test the error budget on one system and seed.

    ``seed`` is the master seed of the noise and of the parameter signs. The
    states come from ``split``. The rules were fixed for errors of the
    equations of the relative size ``WRONG_SHARE``. Another ``share`` is a
    follow-up.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores with the count of dropped states, and the arrays for each
        state from which they come.

    Raises
    ------
    ValueError
        If the precision is not ``double``. Without noise, the model error can
        be close to the float32 rounding error.
    """
    if settings.precision != "double":
        raise ValueError("the error budget needs double precision")
    check_device()
    trial = set_trial(ctx, settings, split)
    # The label and the draw are those of Study.setup, so the signs are equal.
    signs = make_rng(seed, ctx.spec.name, "misspec").choice(
        [-1.0, 1.0], size=len(ctx.spec.params)
    )
    believed = believed_systems(ctx, signs, share)
    parts = _predict_parts(trial, believed, share)
    noisy = noisy_queries(trial, make_rng(seed, ctx.spec.name, "screen-noise"))
    errors, unmoved = _measure_errors(trial, believed, noisy)
    arrays = keep_horizons(
        _predicted_arrays(trial, list(believed), parts) | errors,
        settings.horizons,
    )
    scores = {
        "system": ctx.spec.name,
        "wrong_share": share,
        "states": len(trial.times),
        "fits": (settings.draws + 1) * len(trial.times),
        "fits_without_step": unmoved,
        "horizons": _score_horizons(trial, arrays, parts),
    }
    return scores, arrays


def _predict_parts(
    trial: Trial, believed: dict[str, SystemSpec], share: float
) -> dict[str, np.ndarray]:
    """Return the budget of each believed system, then of each parameter.

    The systems that follow the believed ones have one wrong parameter each.
    ``mimic_share`` needs them.
    """
    spec = trial.ctx.spec
    single = [shift_parameters(spec, {name: share}) for name in spec.params]
    models = [*believed.values(), *single]
    budget = make_budget(trial.ctx, models, trial.last)
    parts = budget(jnp.asarray(trial.window_starts))
    return {k: np.asarray(v) for k, v in parts.items()}


def _predicted_arrays(
    trial: Trial, cases: list[str], parts: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return the predicted sizes for the noise level of the screen."""
    noise = trial.settings.noise
    arrays = {"start": noise * parts["start"]}
    for k, case in enumerate(cases):
        arrays[f"model_{case}"] = np.abs(parts["model"][:, k])
        arrays[f"visible_{case}"] = parts["visible"][:, k] / noise
    return arrays


def _measure_errors(
    trial: Trial, believed: dict[str, SystemSpec], noisy: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Fit and forecast with each believed system.

    ``noisy`` holds the delay vectors with noise, ``(draws, n, D)``.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict[str, int]]
        ``error_<case>``, the root-mean-square error with noise, and
        ``bias_<case>``, the size of the error without noise. Then the number
        of fits that never moved, for each case.
    """
    # The last set of queries has no noise. It measures the model error.
    queries = np.concatenate([noisy, clean_queries(trial)[None]])
    flat = jnp.asarray(queries.reshape(-1, trial.ctx.embed_dim))
    arrays, unmoved = {}, {}
    for case, spec in believed.items():
        kernels = make_kernels(replace(trial.ctx, spec=spec), trial.settings)
        fits = fit_queries(trial, kernels, flat)
        paths = np.asarray(kernels.paths(fits.starts))
        error = paths.reshape(*queries.shape[:2], -1) - trial.truth
        arrays[f"error_{case}"] = np.sqrt(np.mean(error[:-1] ** 2, axis=0))
        arrays[f"bias_{case}"] = np.abs(error[-1])
        unmoved[case] = fits.unmoved
    return arrays, unmoved


def _score_horizons(
    trial: Trial, arrays: dict[str, np.ndarray], parts: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Score the three cases at each horizon."""
    scores = {}
    for j, horizon in enumerate(trial.settings.horizons):
        values = at_horizon(arrays, j)
        model = parts["model"][:, :, horizon]
        mimic = _score_mimic(model, values["start"])
        scores[str(horizon)] = {
            "parameters": score_case(values, "parameters"),
            "term": score_case(values, "term") | {"mimic_share": mimic},
            "exact": score_exact(values),
        }
    return scores


def _score_mimic(model: np.ndarray, start: np.ndarray) -> float:
    """Return the mimic share of the false term at one horizon.

    The columns of ``model`` are the exact, parameter and term cases, then one
    column for each parameter.
    """
    ratio = model / start[:, None]
    table = ratio[np.isfinite(ratio).all(axis=1)]
    return mimic_share(table[:, 2], table[:, 3:])
