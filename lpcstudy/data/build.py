"""Build the measured record of one system for a run."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from lpc.digests import array_digest
from lpc.randomness import make_rng
from lpc.signal.delay_vectors import (
    autocorrelation_time,
    delay_vectors,
    select_delay,
)
from lpc.systems.orbits import guard_orbit, make_flow_step, simulate_trajectory
from lpc.systems.spec import SystemSpec
from lpcstudy.config import StudyConfig
from lpcstudy.data.context import SystemContext
from lpcstudy.data.lyapunov_cache import lyapunov_record
from lpcstudy.data.starts import Starts, draw_starts
from lpcstudy.systems.catalog import SYSTEMS

SPLITS: tuple[str, ...] = ("construction", "calibration", "test")
"""The three evaluation splits, in the order they lie on the trajectory."""

PAIR_STRIDE: int = 5
"""Steps between two training pairs of the state estimator."""


def build_context(
    system: str | SystemSpec,
    config: StudyConfig,
    cache_dir: Path,
    embed_dim: int | None = None,
) -> SystemContext:
    """Make all trajectories, units and splits of one system.

    The three steps are in the docstring of ``lpcstudy.data``.

    Parameters
    ----------
    system : str or SystemSpec
        A key of ``SYSTEMS``, or the description of any other system.
    config : StudyConfig
        The study configuration.
    cache_dir : Path
        The directory for the cached Lyapunov exponents.
    embed_dim : int, optional
        A different embedding dimension than ``config.embedding_dim``.

    Raises
    ------
    OrbitDivergence, RuntimeError, ValueError
        As ``lyapunov_record`` and ``orbits.guard_orbit`` raise them.
    """
    spec = SYSTEMS[system] if isinstance(system, str) else system
    dim = embed_dim or config.embedding_dim
    lam, lyapunov_max = lyapunov_record(spec, cache_dir / "lyapunov.json")
    interval = 1.0 / (config.steps_per_lyapunov * lam)
    simulate = partial(
        _guarded_orbit,
        spec,
        make_flow_step(spec, spec.params, interval),
        int(config.burn_in_lyapunov * config.steps_per_lyapunov),
    )
    # The statistics orbit defines the units, and these are constants of the
    # system. Thus it starts at the registry state for each seed.
    stats, stats_max = simulate("statistics", spec.initial_state, 200_000)
    units = _measure_units(stats, spec.observed_index, config, dim)
    history = (dim - 1) * units.delay
    library_len = history + max(config.library_sizes) + config.horizon_max + 1
    offsets, total = _split_offsets(config, library_len, history, units.spacing)
    # The seed selects the starts on the statistics orbit. The perturbation
    # grows to the size of the attractor in about 14 Lyapunov times, so the
    # first state after the burn-in is a new point of the attractor.
    starts = draw_starts(
        config.seed,
        spec.name,
        stats,
        units.unwhiten,
        config.start_perturbation,
    )
    main, main_max = simulate("main", starts.main_state, total)
    # A separate trajectory, with its own start, trains the state estimator.
    training, training_max = simulate(
        "estimator",
        starts.estimator_state,
        history + PAIR_STRIDE * config.estimator_pairs + 1,
    )
    inputs, targets = _estimator_pairs(
        training, units, config.estimator_pairs, dim
    )
    observed = units.observe(main)
    noise_rng = make_rng(config.seed, spec.name, "library-noise")
    return SystemContext(
        spec=spec,
        lambda_max=lam,
        interval=interval,
        delay=units.delay,
        embed_dim=dim,
        acf_time=units.acf_time,
        spacing=units.spacing,
        obs_mean=units.obs_mean,
        obs_scale=units.obs_scale,
        state_mean=units.state_mean,
        whiten=units.whiten,
        unwhiten=units.unwhiten,
        state_cov=units.state_cov,
        library_states=main[:library_len],
        library_clean=observed[:library_len],
        library_unit_noise=noise_rng.standard_normal(library_len),
        eval_states=main,
        eval_clean=observed,
        split_indices=offsets,
        estimator_inputs=inputs,
        estimator_targets=targets,
        meta={
            "lambda_max": lam,
            "interval": interval,
            "delay": units.delay,
            "ami_delay": units.ami_delay,
            "embed_dim": dim,
            "acf_time": units.acf_time,
            "spacing": units.spacing,
            "obs_scale": units.obs_scale,
            "trajectory_len": total,
            "library_len": library_len,
            "theiler": config.theiler_window,
            "lyapunov_orbit_max_abs": lyapunov_max,
            "trajectory_max_abs": {
                "statistics": stats_max,
                "main": main_max,
                "estimator": training_max,
            },
            **_describe_starts(starts),
            "main_digest": array_digest(main),
            "estimator_digest": array_digest(training),
        },
    )


@dataclass(frozen=True)
class _Units:
    """What the statistics orbit defines: units, delay and state spacing.

    ``delay``, ``acf_time``, ``ami_delay`` and ``spacing`` are in steps. The
    fields that ``SystemContext`` also has are defined there.
    """

    observed_index: int
    obs_mean: float
    obs_scale: float
    state_mean: np.ndarray
    state_cov: np.ndarray
    whiten: np.ndarray
    unwhiten: np.ndarray
    ami_delay: int
    delay: int
    acf_time: float
    spacing: int

    def observe(self, states: np.ndarray) -> np.ndarray:
        """Return the standardized observable of ``states``."""
        return (states[:, self.observed_index] - self.obs_mean) / self.obs_scale


def _guarded_orbit(
    spec: SystemSpec,
    step_fn: Callable,
    burn: int,
    name: str,
    start: np.ndarray,
    length: int,
) -> tuple[np.ndarray, float]:
    """Simulate ``length`` states after ``burn`` discarded steps.

    The orbit guard covers the burn-in too (DEF-0015). Its largest absolute
    value is the second item.
    """
    orbit = simulate_trajectory(step_fn, jnp.asarray(start), burn + length)
    largest = guard_orbit(spec, name, orbit)
    return orbit[burn:], largest


def _measure_units(
    stats: np.ndarray, observed_index: int, config: StudyConfig, dim: int
) -> _Units:
    """Measure the units, the delay and the spacing on the statistics orbit."""
    lt_steps = config.steps_per_lyapunov
    obs_raw = stats[:, observed_index]
    obs_mean, obs_scale = float(obs_raw.mean()), float(obs_raw.std())
    state_cov = np.cov(stats.T)
    whiten, unwhiten = _symmetric_root(state_cov)
    obs_norm = (obs_raw - obs_mean) / obs_scale
    # The delay tau_d is the first minimum of the average mutual information
    # (AMI). A cap keeps the delay window (D-1) tau_d at one Lyapunov time or
    # less, so that the inverse problem of the window stays well conditioned.
    ami_delay = select_delay(obs_norm, max_lag=3 * lt_steps)
    acf_time = autocorrelation_time(obs_norm, max_lag=50 * lt_steps)
    # The autocorrelation function (ACF) envelope of a phase-coherent system
    # (Rossler) does not decay. Thus the autocorrelation time has a cap of one
    # Lyapunov time (Methods v2, section M3).
    effective_acf = min(acf_time, lt_steps)
    return _Units(
        observed_index=observed_index,
        obs_mean=obs_mean,
        obs_scale=obs_scale,
        state_mean=stats.mean(axis=0),
        state_cov=state_cov,
        whiten=whiten,
        unwhiten=unwhiten,
        ami_delay=ami_delay,
        delay=max(1, int(round(min(ami_delay, lt_steps // (dim - 1))))),
        acf_time=acf_time,
        spacing=max(
            int(math.ceil(config.thinning_factor * effective_acf)),
            config.theiler_window,
        ),
    )


def _symmetric_root(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(C^{-1/2}, C^{1/2})`` of a symmetric positive-definite matrix.

    The function uses the eigendecomposition ``C = V diag(w) V^T``. Thus the
    roots are ``V diag(w^{-1/2}) V^T`` and ``V diag(w^{1/2}) V^T``.
    """
    eigval, eigvec = np.linalg.eigh(cov)
    root = eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T
    inv_root = eigvec @ np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T
    return inv_root, root


def _split_offsets(
    config: StudyConfig, library_len: int, history: int, spacing: int
) -> tuple[dict[str, np.ndarray], int]:
    """Return the state indices per split and the length of the main orbit.

    A gap of one Theiler window, one delay window and ``H_max`` separates the
    library and the splits.
    """
    horizon_max = config.horizon_max
    gap = config.theiler_window + history + horizon_max
    split_sizes = {
        "construction": config.n_construction,
        "calibration": config.n_calibration,
        "test": config.n_test,
    }
    offsets: dict[str, np.ndarray] = {}
    cursor = library_len + gap
    for split in SPLITS:
        start = cursor + history
        offsets[split] = start + spacing * np.arange(split_sizes[split])
        cursor = int(offsets[split][-1]) + horizon_max + gap
    return offsets, cursor


def _estimator_pairs(
    orbit: np.ndarray, units: _Units, count: int, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the training pairs of the state estimator.

    Each pair is a clean delay vector of ``dim`` readings, and the whitened
    state at the start of its window.
    """
    history = (dim - 1) * units.delay
    times = history + PAIR_STRIDE * np.arange(count)
    inputs = delay_vectors(units.observe(orbit), times, units.delay, dim)
    first = orbit[times - history]
    return inputs, (first - units.state_mean) @ units.whiten.T


def _describe_starts(starts: Starts) -> dict[str, dict]:
    """Return the start indices and states as JSON values."""
    return {
        "start_index": {
            "main": starts.main_index,
            "estimator": starts.estimator_index,
        },
        "start_state": {
            "main": [float(v) for v in starts.main_state],
            "estimator": [float(v) for v in starts.estimator_state],
        },
    }
