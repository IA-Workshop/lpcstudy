"""Hold every design constant of the study in one frozen record.

The study design is docs/study/proposal_and_methods_v3.md (v3). Its methods
are in docs/study/methods_experimental_procedures_v2.md (Methods v2). A
*preset* is a named set of design choices: the noise levels, the sizes of
the analog libraries, the number of random draws, and others. The frozen
record ``StudyConfig`` holds all of them, and each result file has a copy. The
pass and fail limits are in ``acceptance``. They are not settings, because a
limit must not change after a result is seen. The later studies (``phase_j``,
``screens``, ``error_law`` and ``rq5``) keep the numbers that only they use.

The five presets are these:

* ``full`` is the design of Methods v2, with no change.
* ``phasej`` is ``full`` with four times the test states (``n_test`` 4000),
  for the held-out replication runs of phase J. All other settings are
  those of ``full``, the test sweep included. See
  docs/study/preregistration_phase_j.md.
* ``pilot`` has smaller sample sizes, but the same design, so that the whole
  study runs on a 2-core CPU.
* ``rq5hd`` is ``full`` on the system rossler_hyper alone, at embedding
  dimension 10.
* ``smoke`` is very small. It is only for tests and quick plumbing checks.

``__main__`` selects a preset by name, and ``seeds.with_seed`` puts a master
seed on it. Most other folders (``data``, ``cells``, ``run``,
``hypotheses``, ``report``) read their settings from it. ``provenance`` writes
a copy of it in each ``results.json``.

Time is in observation steps. One *Lyapunov time* is the time in which
small errors grow by a factor of e. It is ``steps_per_lyapunov`` = 30 steps.
The properties of ``StudyConfig`` convert the settings in Lyapunov times to
steps.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class StudyConfig:
    """Hold all design constants of the study in a frozen record.

    A frozen record cannot change after it is made. To try a different
    setting, make a new record with ``dataclasses.replace``.

    Attributes
    ----------
    name : str
        Preset name (``full``, ``phasej``, ``pilot``, ``rq5hd`` or
        ``smoke``).
    core_systems : tuple[str, ...]
        Systems that go through the primary experiments (stages ii to iv).
    steps_per_lyapunov : int
        Observation steps in one Lyapunov time. This value sets the
        observation interval ``Delta``.
    burn_in_lyapunov : float
        Length of the start-up transient that the run discards, so that the
        trajectory starts on the attractor (Lyapunov times).
    embedding_dim : int
        Delay-embedding dimension ``D``: the number of past values in one
        delay vector.
    theiler_lyapunov : float
        Theiler window (Lyapunov times). The analog search excludes the
        points that are nearer in time than this window, because neighbors
        in time are not independent examples.
    thinning_factor : float
        Distance between two sampled states, in autocorrelation times, so
        that the states are almost independent (dimensionless).
    noise_levels : tuple[float, ...]
        Standard deviations ``rho`` of the observation noise, as fractions
        of ``sigma_x``, the standard deviation of the observable.
    library_sizes : tuple[int, ...]
        Sizes ``n_lib`` of the analog library: the number of stored past
        examples.
    core_noise : float
        Noise level of the core cell, the main pair of noise level and
        library size (fraction of ``sigma_x``).
    core_library : int
        Library size of the core cell.
    library_sweep_noises : tuple[float, ...]
        Noise levels of the library-size sweep (fractions of ``sigma_x``).
    horizon_max_lyapunov : float
        Censoring horizon ``H_max`` (Lyapunov times). The run follows a
        forecast no further than this horizon.
    eval_horizons_lyapunov : tuple[float, ...]
        Horizons of the blending weights (Lyapunov times).
    reference_horizon_lyapunov : float
        Reference horizon ``H_ref`` of the primary endpoints (Lyapunov
        times).
    thresholds : tuple[float, ...]
        Candidate error tolerances ``theta`` (fractions of ``sigma_x``).
    primary_threshold : float
        Tolerance of the allocation horizons (fraction of ``sigma_x``).
    linear_regime_rms : float
        Limit of the small-error regime: the root-mean-square errors of
        both forecasters are below this fraction of ``sigma_x``. This is
        the operational form of assumption A6 of Methods v2 (first-order
        expansions hold). Hypothesis H2a uses it.
    threshold_noise_factor : float
        Factor of the validity rule ``theta >= factor * rho``, with
        ``factor = 3 * sqrt(2)`` (dimensionless).
    n_construction, n_calibration, n_test, n_test_sweep : int
        Number of states in each data split: construction, calibration,
        test, and the smaller test set of the sweeps.
    n_oracle_draws : int
        Number ``M`` of noise draws for each state for the oracle values.
        An *oracle* value uses the true state.
    n_eval_draws : int
        Number of independent noise draws for each state for the
        evaluation.
    noise_sensitivity_draws : int
        Synthetic perturbations for each evaluation draw, for the
        deployable noise sensitivity ``N_hat``. This is a parametric
        bootstrap of the analog search.
    convergence_draws : tuple[int, ...]
        Values of ``M`` in the convergence check V4 of Methods v2.
    convergence_states : int
        Number of states in the convergence check.
    estimator_pairs : int
        Number of training pairs for the state estimator ``psi``.
    estimator_widths : tuple[int, ...]
        Hidden-layer widths in the capacity check of the learned initial
        guess.
    estimator_refine_steps : int
        Levenberg-Marquardt iterations that refine the guess of ``psi``.
        Levenberg-Marquardt is a standard least-squares method. This is
        the model-based stage of ``psi``.
    estimator_epochs : int
        Training epochs (passes over the data) for ``psi``.
    allocator_epochs : int
        Training epochs for the allocator that learns to predict errors.
    allocator_draws : int
        Oracle draws for each construction state to train that allocator.
    regime_counts : tuple[int, ...]
        Regime counts ``K`` of the abstraction curve.
    regime_max_primary : int
        Largest ``K`` for the rule that selects ``K`` (Methods v2, section
        M7).
    bootstrap_resamples : int
        Number of block-bootstrap resamples for the confidence intervals.
    bootstrap_block : int
        Block length of the bootstrap, in consecutive states.
    misspec_levels : tuple[float, ...]
        Relative parameter errors for the misspecification test, which
        makes the physics model wrong on purpose (dimensionless).
    robustness_dims : tuple[int, ...]
        Embedding dimensions of the robustness sweep.
    analog_counts : tuple[int, ...]
        Numbers ``k`` of neighbors that CP averages, in the robustness
        sweep. CP is the analog forecaster (context parroting).
    perturbation_scales : tuple[float, ...]
        Scales of the finite perturbations for ``Lambda_fin`` (multiples of
        ``rho``).
    perturbation_dirs : int
        Number of random directions for ``Lambda_fin``.
    robustness_systems : tuple[str, ...]
        Systems of the robustness sweep.
    error_clip : float
        Clip level ``L`` of a forecast error (units of ``sigma_x``). The clip
        keeps a rare blow-up of an estimate off the attractor from dominating
        a second moment. The clip is part of the quantity that the moments
        estimate, so each change is counted.
    start_perturbation : float
        Size ``eta`` of the random change of a start state (whitened units).
        It grows to the size of the attractor in about ln(1/eta) = 14
        Lyapunov times, which leaves at least 70 of the 100 of the burn-in.
        The margin from the attractor to the edge of its basin is more than
        10^4 eta: about 0.015 to 0.02 for Rossler, and 0.15 to 0.2 for Chua.
    convergence_resamples : int
        Bootstrap resamples of the draws in the convergence check V4.
    seed : int
        Master random seed.
    seed_id : str
        Identifier of the seed: ``DEV-n`` from
        ``seeds/development_seeds.json``, or ``CONF-1`` for a confirmatory
        run. See LPC.PC.7 (seed separation) in
        docs/agent/governance/project-constitution.md. The presets use
        ``DEV-0``, whose value is ``seed``.
    """

    name: str = "full"
    core_systems: tuple[str, ...] = ("lorenz63", "rossler", "chua")
    steps_per_lyapunov: int = 30
    burn_in_lyapunov: float = 100.0
    embedding_dim: int = 7
    theiler_lyapunov: float = 1.0
    thinning_factor: float = 5.0
    noise_levels: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
    library_sizes: tuple[int, ...] = (1_000, 3_162, 10_000, 31_623, 100_000)
    core_noise: float = 0.01
    core_library: int = 10_000
    library_sweep_noises: tuple[float, ...] = (0.01, 0.02)
    horizon_max_lyapunov: float = 8.0
    eval_horizons_lyapunov: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    reference_horizon_lyapunov: float = 1.0
    thresholds: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)
    primary_threshold: float = 0.2
    linear_regime_rms: float = 0.5
    threshold_noise_factor: float = 4.242640687119285
    n_construction: int = 2000
    n_calibration: int = 1000
    n_test: int = 1000
    n_test_sweep: int = 1000
    n_oracle_draws: int = 200
    n_eval_draws: int = 4
    noise_sensitivity_draws: int = 16
    convergence_draws: tuple[int, ...] = (50, 200, 800)
    convergence_states: int = 100
    estimator_pairs: int = 100_000
    estimator_widths: tuple[int, ...] = (64, 128)
    estimator_refine_steps: int = 15
    estimator_epochs: int = 40
    allocator_epochs: int = 40
    allocator_draws: int = 50
    regime_counts: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 12, 16)
    regime_max_primary: int = 8
    bootstrap_resamples: int = 2000
    bootstrap_block: int = 5
    misspec_levels: tuple[float, ...] = (0.05, 0.10)
    robustness_dims: tuple[int, ...] = (5, 7, 10)
    analog_counts: tuple[int, ...] = (1, 5)
    perturbation_scales: tuple[float, ...] = (1.0, 3.0)
    perturbation_dirs: int = 20
    robustness_systems: tuple[str, ...] = ("lorenz63", "rossler")
    error_clip: float = 10.0
    start_perturbation: float = 1e-6
    convergence_resamples: int = 200
    seed: int = 20261005
    seed_id: str = "DEV-0"

    @property
    def horizon_max(self) -> int:
        """Return the censoring horizon ``H_max`` in observation steps."""
        return int(round(self.horizon_max_lyapunov * self.steps_per_lyapunov))

    @property
    def eval_horizons(self) -> tuple[int, ...]:
        """Return the evaluation horizons in observation steps."""
        return tuple(
            int(round(h * self.steps_per_lyapunov))
            for h in self.eval_horizons_lyapunov
        )

    @property
    def reference_horizon(self) -> int:
        """Return the reference horizon ``H_ref`` in observation steps."""
        return int(
            round(self.reference_horizon_lyapunov * self.steps_per_lyapunov)
        )

    @property
    def theiler_window(self) -> int:
        """Return the Theiler window in observation steps."""
        return int(round(self.theiler_lyapunov * self.steps_per_lyapunov))

    def admissible_thresholds(self, noise: float) -> tuple[float, ...]:
        """Return the tolerances that are large enough for the noise level.

        A tolerance ``theta`` has a meaning only if ``theta >= 3 sqrt(2)
        rho``, with ``rho`` the noise level. A smaller tolerance is inside
        the noise. The slack of ``1e-12`` prevents a rejection by round-off
        of a tolerance that is equal to the bound.

        Parameters
        ----------
        noise : float
            Noise level ``rho`` as a fraction of ``sigma_x``.

        Returns
        -------
        tuple[float, ...]
            The admissible tolerances (fractions of ``sigma_x``).
        """
        return tuple(
            t
            for t in self.thresholds
            if t >= self.threshold_noise_factor * noise - 1e-12
        )


FULL = StudyConfig()
"""The design of Methods v2."""

PILOT = replace(
    FULL,
    name="pilot",
    n_construction=600,
    n_calibration=300,
    n_test=500,
    n_test_sweep=300,
    n_eval_draws=2,
    convergence_states=40,
    estimator_pairs=40_000,
    estimator_epochs=25,
    allocator_epochs=25,
    allocator_draws=20,
    bootstrap_resamples=500,
    regime_counts=(2, 3, 4, 5, 6, 8, 12),
)
"""Smaller samples with the same design, for a 2-core CPU."""

SMOKE = replace(
    FULL,
    name="smoke",
    core_systems=("lorenz63",),
    noise_levels=(0.01, 0.02),
    library_sizes=(1_000, 10_000),
    library_sweep_noises=(0.01,),
    n_construction=120,
    n_calibration=60,
    n_test=80,
    n_test_sweep=60,
    n_oracle_draws=30,
    n_eval_draws=1,
    noise_sensitivity_draws=4,
    convergence_draws=(10, 30),
    convergence_states=10,
    estimator_pairs=5_000,
    estimator_widths=(32,),
    estimator_epochs=3,
    allocator_epochs=3,
    allocator_draws=5,
    regime_counts=(2, 3, 4),
    bootstrap_resamples=50,
    misspec_levels=(0.05,),
    robustness_dims=(7,),
    analog_counts=(1,),
    perturbation_scales=(1.0,),
    perturbation_dirs=4,
    robustness_systems=(),
)
"""A very small preset, for tests and plumbing checks."""

PHASEJ = replace(FULL, name="phasej", n_test=4000)
"""``full`` with 4000 test states, for the replication runs of phase J.

Only ``n_test`` and the name are different from ``FULL``. The test split is
the last split of the trajectory (``build.SPLITS``). Thus the construction
and calibration states, and the first 1000 test states (the test sweep),
have the same time indices as in ``full``.
"""

RQ5HD = replace(
    FULL,
    name="rq5hd",
    embedding_dim=10,
    core_systems=("rossler_hyper",),
    robustness_systems=(),
)
"""``full`` on rossler_hyper alone, at embedding dimension D = 10.

The gate run at D = 7 is ``full`` with ``--systems rossler_hyper``. See
docs/agent/notes/rq5/plan-t5cf.md, section 5.1 (higher-dimensional system).
"""

PRESETS: dict[str, StudyConfig] = {
    "full": FULL,
    "phasej": PHASEJ,
    "pilot": PILOT,
    "rq5hd": RQ5HD,
    "smoke": SMOKE,
}
"""The presets by name, for the ``--preset`` option of ``__main__``."""
