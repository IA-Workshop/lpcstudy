"""Make the trajectories, the units and the data splits of each experiment.

The study needs long, noise-free time series of three chaotic systems. This
module makes them one time for each system. It puts them in a
``SystemContext``, which ``pipeline``, ``ensemble``, ``oracle``,
``estimation``, ``validation``, ``experiments`` and ``h1`` to ``h3`` read. The
design is docs/study/proposal_and_methods_v3.md (v3), with the data
procedures of docs/study/methods_experimental_procedures_v2.md (Methods v2).

The module does three steps:

1. **Units.** A *statistics orbit* is a long trajectory from the start state
   of the system registry. It gives the units of the study:

   * the mean and the standard deviation ``sigma_x`` of the observation;
   * the covariance ``C`` of the state. *Whitened* states are states scaled
     by ``C^{-1/2}``, so that each direction has unit variance;
   * the delay ``tau_d`` and the autocorrelation time (steps);
   * the Lyapunov exponent, which sets the time unit
     (1 Lyapunov time = 30 steps).
2. **Trajectories.** The main trajectory and a separate trajectory for the
   training of the state estimator start from points of the statistics
   orbit that the seed selects (:func:`draw_starts`). Each discards the same
   *burn-in* (the start-up transient). The statistics orbit starts at the
   registry state for each seed, so the units do not depend on the seed.
3. **Splits.** The main trajectory, after the burn-in, has these segments::

       [library segment][gap][construction][gap][calibration][gap][test]

   The library holds the stored past examples of the analog forecaster
   (CP). The construction set fits the rules, the calibration set tunes
   them, and the test set scores them. Each of these three *evaluation
   sets* holds states ``spacing`` steps apart. Each state has a lead of
   ``(D-1) tau_d`` steps (its delay history) and a tail of ``H_max`` steps
   (its forecast check). Each gap is longer than
   ``theiler + (D-1) tau_d + H_max`` steps. Thus no window of one set
   overlaps another set or the library (Methods v2, section M8, leakage
   rules).

The module also has :func:`make_rng`, the only source of random numbers in
the package, and :func:`sklearn_seed`, which makes seeds that scikit-learn
accepts.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .config import StudyConfig
from .embedding import autocorrelation_time, delay_vectors, select_delay
from .provenance import array_digest
from .systems import (
    SYSTEMS,
    OrbitDivergence,
    SystemSpec,
    checked_bound,
    guard_orbit,
    lyapunov_guarded,
    make_flow_step,
    simulate_trajectory,
)

# The three evaluation splits, in the order they lie on the trajectory.
SPLITS: tuple[str, ...] = ("construction", "calibration", "test")


def make_rng(seed: int, *keys: object) -> np.random.Generator:
    """Make a repeatable random generator for one purpose.

    The same ``seed`` and labels always give the same stream. Different
    labels give independent streams. Thus a new random step in one place
    cannot change the numbers of a different place.

    Parameters
    ----------
    seed : int
        The master seed.
    *keys : object
        Labels (system, split, purpose, ...). The function joins them with
        "|" and adds their CRC-32 checksum to the seed.

    Returns
    -------
    np.random.Generator
        An independent generator for that purpose.
    """
    label = "|".join(str(k) for k in keys).encode()
    return np.random.default_rng([seed, zlib.crc32(label)])


START_PERTURBATION: float = 1e-6
"""Size ``eta`` of the perturbation of a start state (whitened units).

A mathematics check set this value. The perturbation grows to the size of
the attractor in about ln(1/eta) = 14 Lyapunov times. This leaves at least
70 of the 100 Lyapunov times of the burn-in. The margin from the attractor
to the edge of its basin is more than 10^4 eta: about 0.015 to 0.02 for
Rossler, and 0.15 to 0.2 for Chua (whitened units)."""


class Starts(NamedTuple):
    """Hold the start states of the two data trajectories.

    The seed selects these start states.

    Attributes
    ----------
    main_index, estimator_index : int
        The index ``k`` into the statistics orbit after its burn-in.
    main_state, estimator_state : np.ndarray
        The start state ``stats[k] + eta C^{1/2} u``, shape ``(m,)`` for a
        state of dimension ``m``, float64. ``u`` is a standard normal vector.
    """

    main_index: int
    main_state: np.ndarray
    estimator_index: int
    estimator_state: np.ndarray


def draw_starts(
    seed: int,
    system: str,
    stats: np.ndarray,
    unwhiten: np.ndarray,
    eta: float = START_PERTURBATION,
) -> Starts:
    """Draw the start states of the main and the estimator trajectories.

    The draws come from one generator ``make_rng(seed, "start", system)``,
    in this order: ``k_main`` (``integers(0, n)``), ``u_main``
    (``standard_normal(m)``), ``k_est`` and ``u_est``. A start is
    ``stats[k] + eta * (unwhiten @ u)``. This is a point of the sampled
    *invariant measure* (the long-run distribution of the states), moved by
    ``eta`` (whitened units) in a random direction. The label has no
    embedding dimension. Thus the robustness variants of one system, which
    change ``D``, have the same start (common random numbers). This choice
    decides from which points of the attractor the data of the study come.

    Parameters
    ----------
    seed : int
        The master seed (``config.seed``). It can be any non-negative
        integer, also a 62-bit integer.
    system : str
        The system name, which is a label of the generator.
    stats : np.ndarray
        The statistics orbit after its burn-in, shape ``(n, m)`` for ``n``
        states of dimension ``m``.
    unwhiten : np.ndarray
        ``C^{1/2}``, shape ``(m, m)``.
    eta : float, optional
        The size of the perturbation (whitened units).

    Returns
    -------
    Starts
        The two indices and start states.
    """
    rng = make_rng(seed, "start", system)
    n_states, dim = stats.shape
    main_index = int(rng.integers(0, n_states))
    main_noise = rng.standard_normal(dim)
    estimator_index = int(rng.integers(0, n_states))
    estimator_noise = rng.standard_normal(dim)
    return Starts(
        main_index,
        stats[main_index] + eta * (unwhiten @ main_noise),
        estimator_index,
        stats[estimator_index] + eta * (unwhiten @ estimator_noise),
    )


SKLEARN_SEED_LIMIT: int = 2**32
"""Upper limit (not included) of a scikit-learn ``random_state``.

scikit-learn accepts ``random_state`` only in ``[0, 2**32 - 1]``."""


def sklearn_seed(seed: int, label: str) -> int:
    """Make a seed that scikit-learn accepts for ``random_state=``.

    The scikit-learn function ``check_random_state`` raises ``ValueError``
    for a seed of ``2**32`` or more. The registered seeds DEV-1 to DEV-4 and
    each 62-bit confirmatory seed are above this limit. The function returns
    a seed in the range without change, so the streams of seeds below
    ``2**32`` (DEV-0) do not change. For other seeds, it makes a 32-bit value
    from ``make_rng(seed, "sklearn", label)``. See DEC-0008 B (scikit-learn
    seeds) in docs/agent/records/decisions.md.

    Parameters
    ----------
    seed : int
        The master seed (``config.seed``).
    label : str
        The purpose of the estimator. Use a different label at each
        ``random_state=`` site.

    Returns
    -------
    int
        ``seed`` if ``0 <= seed < 2**32``, else an integer in ``[0, 2**32)``
        that is a deterministic function of ``(seed, label)``.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If ``seed`` is negative.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if seed < SKLEARN_SEED_LIMIT:
        return int(seed)
    return int(
        make_rng(int(seed), "sklearn", label).integers(0, SKLEARN_SEED_LIMIT)
    )


@dataclass
class SystemContext:
    """Hold the data of one system that do not depend on noise or library size.

    :func:`build_context` makes one context for each system. The arrays are
    float64. ``L`` is the library length, ``T`` the length of the evaluation
    trajectory, and ``m`` the state dimension.

    Attributes
    ----------
    spec : SystemSpec
        The system description (equations, parameters, start state).
    lambda_max : float
        The largest Lyapunov exponent (per natural time unit of the
        equations). It is the growth rate of very small errors.
    interval : float
        The observation interval ``Delta`` (natural time units). One step is
        one interval.
    delay : int
        The delay ``tau_d`` in steps.
    embed_dim : int
        The embedding dimension ``D``.
    acf_time : int
        The autocorrelation time of ``x`` in steps (envelope definition, see
        :func:`lpcstudy.embedding.autocorrelation_time`).
    spacing : int
        The distance between sampled states (steps).
    obs_mean, obs_scale : float
        The mean and the standard deviation ``sigma_x`` of the observation
        (observation units).
    state_mean : np.ndarray
        The mean of the invariant measure, shape ``(m,)``.
    whiten, unwhiten : np.ndarray
        ``C^{-1/2}`` and ``C^{1/2}``, shape ``(m, m)``. They change states
        to whitened states and back.
    state_cov : np.ndarray
        The covariance ``C = np.cov(stats.T)`` of the invariant measure,
        from which ``whiten`` and ``unwhiten`` come. The context keeps it
        for the platform record.
    library_states : np.ndarray
        The latent (hidden) library states, shape ``(L, m)``.
    library_clean : np.ndarray
        The normalized noise-free library observations, shape ``(L,)``.
    library_unit_noise : np.ndarray
        Standard normal library noise, shape ``(L,)``. A later step
        multiplies it by the noise level ``rho`` (fraction of sigma_x).
    eval_states : np.ndarray
        The latent states of the evaluation trajectory, shape ``(T, m)``.
    eval_clean : np.ndarray
        The normalized noise-free observations of the evaluation
        trajectory, shape ``(T,)``.
    split_indices : dict[str, np.ndarray]
        The time indices of each split, into the evaluation trajectory.
    estimator_inputs : np.ndarray
        Noise-free delay vectors for the training of the state estimator
        ``psi``.
    estimator_targets : np.ndarray
        The whitened latent states at the *start* of each delay window
        (``s_{t-(D-1) tau}``), in the order of ``estimator_inputs``. The
        learned estimate is the initial value of a Gauss-Newton refinement
        in these coordinates.
    meta : dict
        Diagnostic data: sizes, timings, and these items.

        * Orbit maxima of the *orbit guard* (the check that refuses a
          diverging orbit). ``lyapunov_orbit_max_abs`` is the maximum of the
          Lyapunov orbit. ``trajectory_max_abs`` has the keys
          ``statistics``, ``main`` and ``estimator``. Each value is
          ``max |x|`` of that orbit, with the burn-in.
        * The start states: ``start_index`` and ``start_state``, with the
          keys ``main`` and ``estimator``. Each is the raw start, before the
          burn-in.
        * ``main_digest`` and ``estimator_digest``: the SHA-256 digests of
          the main and estimator trajectories after the burn-in (float64,
          C order, see ``provenance.array_digest``). They show if two runs
          used the same trajectory, which sets the tier of a comparison
          between devices. ``context_record`` writes them to the results.
    """

    spec: SystemSpec
    lambda_max: float
    interval: float
    delay: int
    embed_dim: int
    acf_time: int
    spacing: int
    obs_mean: float
    obs_scale: float
    state_mean: np.ndarray
    whiten: np.ndarray
    unwhiten: np.ndarray
    state_cov: np.ndarray
    library_states: np.ndarray
    library_clean: np.ndarray
    library_unit_noise: np.ndarray
    eval_states: np.ndarray
    eval_clean: np.ndarray
    split_indices: dict[str, np.ndarray]
    estimator_inputs: np.ndarray
    estimator_targets: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def history(self) -> int:
        """Return the delay-window length ``(D-1) tau_d`` in steps."""
        return (self.embed_dim - 1) * self.delay

    def library_admissible(self, size: int, horizon_max: int) -> np.ndarray:
        """Return the library indices that can be analogs.

        An *analog* is a past library state that CP uses. It needs a full
        delay window before it and ``horizon_max`` future values after it.
        Thus only some library times can be analogs.

        Parameters
        ----------
        size : int
            The library size ``n_lib``.
        horizon_max : int
            The largest forecast horizon (steps). Each analog needs this
            number of future values.

        Returns
        -------
        np.ndarray
            Library time indices ``i`` with full history and full future.

        Raises
        ------
        ValueError
            If the stored library is too short for ``size`` and
            ``horizon_max``.
        """
        indices = np.arange(self.history, self.history + size)
        if indices[-1] + horizon_max >= len(self.library_clean):
            raise ValueError("library segment too short for requested size")
        return indices

    def whiten_states(self, states: np.ndarray) -> np.ndarray:
        """Return the latent states in whitened coordinates.

        The whitened state is ``C^{-1/2} (s - mean)`` (dimensionless).
        """
        return (states - self.state_mean) @ self.whiten.T


def _symmetric_root(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(C^{-1/2}, C^{1/2})`` of a symmetric positive-definite matrix.

    The function uses the eigendecomposition ``C = V diag(w) V^T``. Thus the
    roots are ``V diag(w^{-1/2}) V^T`` and ``V diag(w^{1/2}) V^T``.
    """
    eigval, eigvec = np.linalg.eigh(cov)
    root = eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T
    inv_root = eigvec @ np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T
    return inv_root, root


def lyapunov_record(spec: SystemSpec, cache: Path) -> tuple[float, float]:
    """Return the largest Lyapunov exponent and the orbit maximum, with a cache.

    The exponent sets the time unit of the study. It needs a long trajectory,
    so the function computes it one time and keeps it in a cache file. The
    cache holds ``{name: {"lambda_max": ..., "orbit_max_abs": ...}}``. The
    function reads an entry in this form and does not compute it again. An
    *old-form entry* is a bare number, from before the orbit guard. The
    function computes it again one time, with the guard. The IEEE bytes of
    the new value must be equal to the cached value. Then the function
    writes the entry in the new form. See DEC-0017 Q1 (diverging orbit
    refuses the run) in docs/agent/records/decisions.md.

    Parameters
    ----------
    spec : SystemSpec
        The system description. It must have ``orbit_bound``.
    cache : Path
        The JSON file of the exponents from earlier computations.

    Returns
    -------
    tuple[float, float]
        The exponent (per natural time unit), and ``max |x|`` over the orbit
        that gave it.

    Raises
    ------
    OrbitDivergence
        If a computed orbit fails the guard, or a cached ``orbit_max_abs``
        is above the bound or is not finite.
    RuntimeError
        If the new value of an old-form entry is different in one bit or
        more.
    ValueError
        If the bound is not usable, or the entry is not a number and not a
        complete entry in the new form.
    """
    bound = checked_bound(spec)
    store = json.loads(cache.read_text()) if cache.exists() else {}
    entry = store.get(spec.name)
    if isinstance(entry, dict):
        if set(entry) != {"lambda_max", "orbit_max_abs"} or not all(
            isinstance(v, float) for v in entry.values()
        ):
            raise ValueError(
                f"{cache}: entry '{spec.name}' is malformed: {entry!r}"
            )
        if not entry["orbit_max_abs"] <= bound:  # also refuses NaN
            raise OrbitDivergence(
                f"{cache}: cached orbit max|x| {entry['orbit_max_abs']!r} of "
                f"'{spec.name}' exceeds the bound {bound:g}"
            )
        return entry["lambda_max"], entry["orbit_max_abs"]
    if entry is not None and (
        isinstance(entry, bool) or not isinstance(entry, (int, float))
    ):
        raise ValueError(
            f"{cache}: entry '{spec.name}' is malformed: {entry!r}"
        )
    interval = 20 * spec.max_dt
    lam, largest = lyapunov_guarded(
        spec,
        interval,
        n_steps=spec.lyapunov_steps,
        burn_in=5_000,
    )
    if entry is not None and struct.pack("<d", lam) != struct.pack(
        "<d",
        float(entry),
    ):
        raise RuntimeError(
            f"{cache}: legacy exponent of '{spec.name}' {float(entry)!r} "
            f"differs from the "
            f"recomputation under the orbit guard {lam!r} (a CPU, XLA build or "
            f"code change; "
            "delete the cache entry only after the owner has seen this)"
        )
    store[spec.name] = {"lambda_max": lam, "orbit_max_abs": largest}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(store, indent=2))
    return lam, largest


def build_context(
    system: str,
    config: StudyConfig,
    cache_dir: Path,
    embed_dim: int | None = None,
) -> SystemContext:
    """Make all trajectories, units and splits of one system.

    The function does the three steps of the module docstring. It measures
    the units on the statistics orbit, and it simulates the main trajectory
    and the estimator trajectory from the seed-selected starts. Then it cuts
    the main trajectory into the library and the evaluation segments.

    Parameters
    ----------
    system : str
        A key of ``SYSTEMS``.
    config : StudyConfig
        The study configuration.
    cache_dir : Path
        The directory for the cached Lyapunov exponents.
    embed_dim : int, optional
        A different embedding dimension than ``config.embedding_dim``, for
        the robustness variants.

    Returns
    -------
    SystemContext
        The context, with all fields set.

    Raises
    ------
    OrbitDivergence, RuntimeError, ValueError
        As ``lyapunov_record`` and ``systems.guard_orbit`` raise them.
    """
    spec = SYSTEMS[system]
    dim = embed_dim or config.embedding_dim
    lam, lyapunov_max = lyapunov_record(spec, cache_dir / "lyapunov.json")
    interval = 1.0 / (config.steps_per_lyapunov * lam)
    step_fn = make_flow_step(spec, spec.params, interval)
    burn = int(config.burn_in_lyapunov * config.steps_per_lyapunov)
    # The statistics trajectory gives sigma_x, the invariant covariance, the
    # delay and the autocorrelation time. It starts at the registry state for
    # each seed, because it defines the units (sigma_x, C, tau_d, spacing,
    # lambda), and these are constants of the system. The seed selects the
    # starts of the data trajectories below.
    stats, stats_max = _guarded_orbit(
        spec, step_fn, "statistics", spec.initial_state, burn, 200_000
    )
    units = _measure_units(stats, spec.observed_index, config, dim)
    history = (dim - 1) * units.delay
    library_len = history + max(config.library_sizes) + config.horizon_max + 1
    offsets, total = _split_offsets(config, library_len, history, units.spacing)
    # The seed selects the starts on the statistics orbit. Each data trajectory
    # discards the same burn-in as the statistics orbit. The perturbation grows
    # to the size of the attractor in about 14 Lyapunov times, so the first
    # kept state is a new point of the attractor.
    starts = draw_starts(config.seed, system, stats, units.unwhiten)
    main, main_max = _guarded_orbit(
        spec, step_fn, "main", starts.main_state, burn, total
    )
    # A separate trajectory, with its own start, trains the state estimator.
    stride = 5
    est_traj, est_max = _guarded_orbit(
        spec,
        step_fn,
        "estimator",
        starts.estimator_state,
        burn,
        history + stride * config.estimator_pairs + 1,
    )
    est_idx = history + stride * np.arange(config.estimator_pairs)

    def observe(states: np.ndarray) -> np.ndarray:
        """Return the standardized observable of ``states``."""
        return (
            states[:, spec.observed_index] - units.obs_mean
        ) / units.obs_scale

    library_states = main[:library_len]
    noise_rng = make_rng(config.seed, system, "library-noise")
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
        library_states=library_states,
        library_clean=observe(library_states),
        library_unit_noise=noise_rng.standard_normal(library_len),
        eval_states=main,
        eval_clean=observe(main),
        split_indices=offsets,
        estimator_inputs=delay_vectors(
            observe(est_traj), est_idx, units.delay, dim
        ),
        estimator_targets=(est_traj[est_idx - history] - units.state_mean)
        @ units.whiten.T,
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
                "estimator": est_max,
            },
            "start_index": {
                "main": starts.main_index,
                "estimator": starts.estimator_index,
            },
            "start_state": {
                "main": [float(v) for v in starts.main_state],
                "estimator": [float(v) for v in starts.estimator_state],
            },
            "main_digest": array_digest(main),
            "estimator_digest": array_digest(est_traj),
        },
    )


@dataclass(frozen=True)
class _Units:
    """What the statistics orbit defines: units, delay and state spacing.

    ``delay``, ``acf_time``, ``ami_delay`` and ``spacing`` are in steps. The
    remaining fields are those of :class:`SystemContext`.
    """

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


def _guarded_orbit(
    spec: SystemSpec,
    step_fn: Callable,
    name: str,
    start: np.ndarray,
    burn: int,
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
