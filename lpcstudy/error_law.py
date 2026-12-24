"""Test the error law of methods version 4.

The law predicts the root-mean-square forecast error of each forecaster at each
state from the local geometry, with no fitted coefficient::

    E_P = rho nu g_H a_P
    E_C = sqrt((eps g_H a_C)^2 + rho^2)
    eps^2 = eps_0^2 + (rho nu N)^2

``rho`` is the noise level, as a fraction of ``sigma_x``. The conditions are

* *recurrence* ``eps_0``: the whitened distance from the state to the analog
  that a noise-free query retrieves;
* *observability* ``nu``: the whitened error of the estimated state for unit
  reading noise;
* *gain* ``g_H``: the largest growth of a small state error in the observation
  after ``H`` steps;
* *alignment* ``a_P``, ``a_C``: the part of the gain that the starting error of
  each forecaster receives, from 0 to 1;
* *noise sensitivity* ``N``: how far the noise moves the retrieved analog
  (``ensemble.retrieval_spread``).

The *growth rate* is the comparison: it implies the gain ``exp(growth H)``. The
*curvature* is a warning: above 1, the second-order part of the error of PLP is
larger than the first-order part.

``measure_law`` makes the arrays for each state with the forecasters of the
study, in float64. ``judge_law`` reads the hypotheses G1 to G6. The statistic
of most of them is the explained share ``S`` of the log error
(``screening.explained_share``), which has slope 1 and a free offset.

The hypotheses and bounds are those of the draft of version 4. They are
not frozen. Until the owner freezes them, each result is exploratory.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from .data import SystemContext, make_rng
from .dynamics import growth_exponent
from .embedding import delay_vectors
from .ensemble import (
    AnalogLibrary,
    ForecastSetup,
    ensemble_moments,
    retrieval_spread,
)
from .estimation import StateEstimator, gof_threshold
from .pipeline import Study
from .screening import (
    ScreenSettings,
    curvature_ratio,
    explained_share,
    make_kernels,
    to_host,
)
from .statistics import (
    Verdict,
    bootstrap_values,
    combine_verdicts,
    criterion_verdict,
    ols_slope,
    percentile_interval,
)
from .systems import F1_STARTS

INF = float("inf")
CRITERIA: dict[str, dict[str, tuple[float, float]]] = {
    "G1": {"gain_physics": (0.0, INF), "gain_analog": (0.0, INF)},
    "G2": {"alignment_physics": (0.05, INF), "alignment_analog": (0.05, INF)},
    "G3": {"slope": (0.8, 1.2)},
    "G4": {"blend": (0.0, INF)},
    "G5": {"at_estimate": (0.5, INF)},
    "G6": {"noise_start": (0.0, INF), "noise_analog": (0.0, INF)},
}
"""The statistics of each hypothesis and the band where each one passes."""

REPORTED = (
    "share_physics_growth",
    "share_physics_gain",
    "share_physics_law",
    "share_analog_growth",
    "share_analog_gain",
    "share_analog_law",
    "share_blend_starts",
    "share_blend_law",
    "slope_without_alignment",
    "slope_growth",
)
"""Statistics with an interval and no verdict."""

CURVATURE_WARNING = 1.0
SEEDS_NEEDED = 4


def window_starts(estimator: StateEstimator, inputs: np.ndarray) -> np.ndarray:
    """Return the fitted window-start states of the estimator of PLP.

    ``StateEstimator.estimate_counted`` returns only the state at the end of
    the window. The geometry needs the state at the start. This function runs
    the same fit from the same starts and keeps the lowest cost.

    Parameters
    ----------
    estimator : StateEstimator
        Estimator with the starts ``"network"``, ``"pair"``, or both.
    inputs : np.ndarray
        Noisy normalized delay vectors, ``(n, D)``.

    Returns
    -------
    np.ndarray
        States in physical units, ``(n, m)``.

    Raises
    ------
    ValueError
        If the estimator uses another start.
    """
    ctx = estimator.ctx
    guesses = []
    for name in estimator.starts:
        if name == "network":
            guess = estimator.network.predict(jnp.asarray(inputs))
        elif name == "pair":
            guess = ctx.estimator_targets[estimator.pair_index(inputs)]
        else:
            raise ValueError(f"no window start for the start {name!r}")
        guesses.append(jnp.asarray(guess))
    refine = estimator.refinement().refine

    def fit(target: jnp.ndarray, starts: jnp.ndarray) -> jnp.ndarray:
        """Return the state of the lowest cost; a tie keeps the first."""
        finals, details = jax.vmap(refine, (0, None))(starts, target)
        return finals[jnp.argmin(details[0])]

    fitted = jax.jit(jax.vmap(fit, (0, 1)))(
        jnp.asarray(inputs), jnp.stack(guesses)
    )
    return ctx.state_mean + np.asarray(fitted) @ np.asarray(ctx.unwhiten).T


def analog_parts(
    ctx: SystemContext,
    library: AnalogLibrary,
    times: np.ndarray,
    noise: float,
    draws: tuple[np.ndarray, np.ndarray],
    rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return the starting error of CP, its two causes and their alignment.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    library : AnalogLibrary
        Analog library.
    times : np.ndarray
        Time indices of the ``n`` states in the evaluation orbit.
    noise : float
        Noise level ``rho``.
    draws : tuple[np.ndarray, np.ndarray]
        Unit noise ``(n, M, D)`` of the forecasts, and independent unit noise
        ``(n, R, D)`` that measures the noise sensitivity.
    rows : np.ndarray
        Sensitivity of the observation to the whitened state, ``(n, nH, m)``.

    Returns
    -------
    dict[str, np.ndarray]
        ``start``: ``eps``, the root-mean-square offset over the forecast
        draws. ``quiet_start``: ``eps_0``. ``noise_sensitivity``: ``N`` from
        the independent draws. ``analog_aligned``, ``quiet_aligned`` and
        ``spread_aligned``, each ``(n, nH)``: the first-order forecast error
        of the offsets, of the noise-free offset, and of the spread of the
        analogs over the independent draws.
    """
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    truth = ctx.whiten_states(ctx.eval_states[times])

    def retrieve(unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the offsets and the delay vectors of the analogs."""
        noisy = (clean[:, None] + noise * unit).reshape(-1, ctx.embed_dim)
        found, _ = library.query(noisy, 1)
        states = ctx.whiten_states(ctx.library_states[found[:, 0]])
        shape = (*unit.shape[:2], -1)
        return (
            states.reshape(shape) - truth[:, None],
            library.analog_vectors(found).reshape(shape),
        )

    def forward(offsets: np.ndarray) -> np.ndarray:
        """Return the root-mean-square first-order forecast error."""
        ahead = np.einsum("nhi,nki->nkh", rows, offsets)
        return np.sqrt(np.mean(ahead**2, axis=1))

    offsets, _ = retrieve(draws[0])
    others, vectors = retrieve(draws[1])
    quiet, _ = retrieve(np.zeros((len(times), 1, ctx.embed_dim)))
    return {
        "start": np.sqrt(np.mean(np.sum(offsets**2, axis=2), axis=1)),
        "quiet_start": np.linalg.norm(quiet[:, 0], axis=1),
        "noise_sensitivity": retrieval_spread(vectors, noise),
        "analog_aligned": forward(offsets),
        "quiet_aligned": forward(quiet),
        "spread_aligned": forward(others - others.mean(axis=1, keepdims=True)),
    }


def measure_law(
    study: Study, setup: ForecastSetup, horizons: tuple[int, ...]
) -> tuple[dict[str, np.ndarray], dict]:
    """Measure the errors and the conditions of the test states.

    Parameters
    ----------
    study : Study
        The study. Its configuration sets the number of states, analogs and
        draws, and the seed.
    setup : ForecastSetup
        The forecasters of one system at one noise level.
    horizons : tuple[int, ...]
        Forecast horizons (steps), in increasing order.

    Returns
    -------
    tuple[dict[str, np.ndarray], dict]
        The arrays for each state (float64), and the counts of clipped errors,
        replacements and non-finite fits.
    """
    ctx, noise, config = setup.ctx, setup.noise, study.config
    window, last = config.steps_per_lyapunov, horizons[-1]
    lead = np.asarray(horizons)
    library = AnalogLibrary.build(ctx, noise, config.core_library, last)
    unit = study.unit_noise(
        ctx, "test", "oracle", config.n_oracle_draws, ctx.embed_dim
    )
    spread = study.unit_noise(
        ctx, "test", "law-spread", config.n_oracle_draws, ctx.embed_dim
    )
    moments = ensemble_moments(setup, library, "test", unit, lead)

    # The cost of a good fit is rho^2 times chi^2 with D - m degrees.
    limit = noise**2 * gof_threshold(ctx.embed_dim - ctx.spec.dim)
    poor = ~(moments.lm_residual <= limit)

    times = ctx.split_indices["test"]
    old = ctx.eval_states[times - ctx.history]
    settings = ScreenSettings(
        noise=noise,
        library=config.core_library,
        horizons=tuple(sorted({window, *horizons})),
        precision="double",
    )
    kernels = make_kernels(ctx, settings)
    exact = to_host(kernels.geometry(jnp.asarray(old)))
    gain = np.linalg.norm(exact["rows"], axis=2)
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    guess = window_starts(setup.estimator, clean + noise * unit[:, 0])
    estimate = to_host(kernels.geometry(jnp.asarray(guess)))
    arrays = {
        "physics_error": np.sqrt(moments.sq_plp),
        "analog_error": np.sqrt(moments.sq_cp),
        "observability": exact["observability"],
        "gain": gain[:, lead],
        "growth": growth_exponent(gain[:, 1:], window),
        "physics_law": noise * exact["directional"][:, lead],
        "physics_at_estimate": noise * estimate["directional"][:, lead],
        "curvature": curvature_ratio(
            ctx, kernels, old, exact, noise, jnp.float64
        )[:, lead],
        **analog_parts(
            ctx, library, times, noise, (unit, spread), exact["rows"][:, lead]
        ),
    }
    counts = {
        "forecasts": int(unit.shape[0] * unit.shape[1] * len(horizons)),
        **(moments.clip_entries or {}),
        "fits": int(unit.shape[0] * unit.shape[1]),
        "poor_fits": int(np.sum(poor)),
        "states_with_poor_fit": int(np.sum(poor.any(axis=1))),
    }
    return arrays, counts


def law_predictions(
    arrays: dict[str, np.ndarray], column: int, horizon: int, noise: float
) -> dict[str, np.ndarray]:
    """Return the measured and the predicted errors at one horizon.

    Parameters
    ----------
    arrays : dict[str, np.ndarray]
        Output of ``measure_law``.
    column : int
        Column of the horizon in the arrays.
    horizon : int
        The horizon (steps).
    noise : float
        Noise level ``rho``.
    """
    gain = arrays["gain"][:, column]
    implied = np.exp(arrays["growth"] * horizon)
    start, seen = arrays["start"], noise * arrays["observability"]
    quiet = arrays["quiet_aligned"][:, column]
    spread = arrays["spread_aligned"][:, column]
    # The copied analog value carries the noise of its own reading.
    return {
        "physics": arrays["physics_error"][:, column],
        "analog": arrays["analog_error"][:, column],
        "physics_start": seen,
        "physics_growth": seen * implied,
        "physics_gain": seen * gain,
        "physics_law": arrays["physics_law"][:, column],
        "physics_guess": arrays["physics_at_estimate"][:, column],
        "start": start,
        "start_quiet": arrays["quiet_start"],
        "start_noisy": np.hypot(
            arrays["quiet_start"], seen * arrays["noise_sensitivity"]
        ),
        "analog_growth": np.hypot(start * implied, noise),
        "analog_gain": np.hypot(start * gain, noise),
        "analog_law": np.hypot(arrays["analog_aligned"][:, column], noise),
        "analog_quiet": np.hypot(quiet, noise),
        "analog_noisy": np.sqrt(quiet**2 + spread**2 + noise**2),
    }


def law_statistics(logs: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the statistics of G1 to G6 and the reported ones.

    ``logs`` holds the logarithms of the output of ``law_predictions``.
    """

    def share(name: str, target: str) -> float:
        """Return the explained share of a target."""
        return explained_share(logs[name], logs[target])

    def ratio(physics: str, analog: str) -> float:
        """Return the explained share of the log ratio of the errors."""
        return explained_share(
            logs[physics] - logs[analog], logs["physics"] - logs["analog"]
        )

    physics = {
        k: share(f"physics_{k}", "physics") for k in ("growth", "gain", "law")
    }
    analog = {
        k: share(f"analog_{k}", "analog") for k in ("growth", "gain", "law")
    }
    starts = ratio("physics_start", "start")
    aligned = ratio("physics_law", "analog_law")
    return {
        "gain_physics": physics["gain"] - physics["growth"],
        "gain_analog": analog["gain"] - analog["growth"],
        "alignment_physics": physics["law"] - physics["gain"],
        "alignment_analog": analog["law"] - analog["gain"],
        "slope": ols_slope(logs["physics_law"], logs["physics"]),
        "blend": aligned - starts,
        "at_estimate": share("physics_guess", "physics"),
        "noise_start": share("start_noisy", "start")
        - share("start_quiet", "start"),
        "noise_analog": share("analog_noisy", "analog")
        - share("analog_quiet", "analog"),
        **{f"share_physics_{k}": v for k, v in physics.items()},
        **{f"share_analog_{k}": v for k, v in analog.items()},
        "share_blend_starts": starts,
        "share_blend_law": aligned,
        "slope_without_alignment": ols_slope(
            logs["physics_gain"], logs["physics"]
        ),
        "slope_growth": ols_slope(logs["physics_growth"], logs["physics"]),
    }


def judge_law(
    predictions: dict[str, np.ndarray],
    curvature: np.ndarray,
    rng: np.random.Generator,
    resamples: int,
    block: int,
    level: float = 0.95,
) -> dict:
    """Read the hypotheses for one system, seed and horizon.

    Parameters
    ----------
    predictions : dict[str, np.ndarray]
        Output of ``law_predictions``.
    curvature : np.ndarray
        Curvature of each state at the horizon.
    rng : np.random.Generator
        Generator of the bootstrap. All statistics share the resamples.
    resamples, block : int
        Number of resamples and block length (states).
    level : float, optional
        Confidence level.

    Returns
    -------
    dict
        The verdict of each hypothesis, the estimate and interval of each
        statistic, the number of dropped states, and the curvature warning.
        A state is dropped if a value is not finite or not positive.
    """
    table = np.column_stack(list(predictions.values()))
    keep = (np.isfinite(table) & (table > 0)).all(axis=1)
    logs = {k: np.log(v[keep]) for k, v in predictions.items()}
    kept = int(keep.sum())
    names = [n for parts in CRITERIA.values() for n in parts] + list(REPORTED)

    def values(index: np.ndarray) -> np.ndarray:
        """Return all statistics of a resample."""
        with np.errstate(divide="ignore", invalid="ignore"):
            found = law_statistics({k: v[index] for k, v in logs.items()})
        return np.array([found[n] for n in names])

    if kept < 2:
        raise ValueError(f"only {kept} states have finite positive values")
    point, draws = bootstrap_values(values, kept, resamples, block, rng)
    statistics = {}
    for k, name in enumerate(names):
        lower, upper, failed = percentile_interval(draws[:, k], level)
        statistics[name] = {
            "estimate": float(point[k]),
            "interval": [lower, upper],
            "failed_resamples": failed,
        }
    parts: dict[str, dict] = {}
    for hypothesis, bands in CRITERIA.items():
        found = {}
        for name, band in bands.items():
            entry = statistics[name]
            closed = (hypothesis == "G3",) * 2
            verdict, reason = criterion_verdict(
                entry["estimate"],
                *entry["interval"],
                band,
                closed,
                n_states=kept,
            )
            found[name] = {"verdict": verdict, "reason": reason}
        parts[hypothesis] = {
            "verdict": combine_verdicts(p["verdict"] for p in found.values()),
            "parts": found,
        }
    return {
        "states": kept,
        "dropped": int((~keep).sum()),
        "hypotheses": parts,
        "statistics": statistics,
        "curvature": curvature_warning(logs, curvature[keep]),
    }


def curvature_warning(
    logs: dict[str, np.ndarray], curvature: np.ndarray
) -> dict:
    """Compare the law in the states with and without the warning.

    The miss of a state is ``|log(measured / predicted)|`` of PLP, after the
    median over all states is removed.
    """
    gap = logs["physics"] - logs["physics_law"]
    miss = np.abs(gap - np.median(gap))
    # A curvature that is not finite also raises the warning.
    flagged = ~(curvature <= CURVATURE_WARNING)
    return {
        "flagged": int(flagged.sum()),
        "miss_flagged": (
            float(np.median(miss[flagged])) if flagged.any() else None
        ),
        "miss_other": (
            float(np.median(miss[~flagged])) if (~flagged).any() else None
        ),
    }


def combine_seeds(verdicts: Iterable[Verdict]) -> Verdict:
    """Combine the verdicts of one system over the seeds.

    The system passes if at least ``SEEDS_NEEDED`` seeds pass and none fails.
    It fails if at least ``SEEDS_NEEDED`` seeds fail and none passes.
    """
    listed = list(verdicts)
    passed, failed = listed.count("pass"), listed.count("fail")
    if passed >= SEEDS_NEEDED and not failed:
        return "pass"
    if failed >= SEEDS_NEEDED and not passed:
        return "fail"
    return "inconclusive"


def run_law(
    study: Study, system: str, horizons: tuple[int, ...]
) -> tuple[dict, dict[str, np.ndarray]]:
    """Measure and judge the law for one system.

    Parameters
    ----------
    study : Study
        The study.
    system : str
        System name.
    horizons : tuple[int, ...]
        Forecast horizons (steps).

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores and the arrays for each state.
    """
    config = study.config
    ctx = study.context(system)
    setup = study.setup(ctx, config.core_noise)
    # A fit from the network alone sometimes ends in a wrong minimum. The law
    # describes the error of a fit that finds the right one, so version 4 uses
    # the two starts on every system.
    setup = replace(setup, estimator=replace(setup.estimator, starts=F1_STARTS))
    arrays, counts = measure_law(study, setup, horizons)
    cells = {}
    for column, horizon in enumerate(horizons):
        predictions = law_predictions(arrays, column, horizon, setup.noise)
        rng = make_rng(config.seed, ctx.spec.name, "bootstrap", "error-law")
        cells[str(horizon)] = judge_law(
            predictions,
            arrays["curvature"][:, column],
            rng,
            config.bootstrap_resamples,
            config.bootstrap_block,
        )
    return {"system": system, "counts": counts, "horizons": cells}, arrays
