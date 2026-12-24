"""List the systems that the package knows, with their parameters.

To add a system, write its equations in ``fields`` and add a ``SystemSpec`` to
``SYSTEMS``.
"""

from __future__ import annotations

from dataclasses import dataclass

from lpc.systems.fields import (
    VectorField,
    chua_field,
    hindmarsh_rose_field,
    hyper_jha_field,
    lorenz63_field,
    lorenz84_field,
    lorenz96_ring_field,
    rossler_field,
    rossler_hyper_field,
    rossler_zfirst_field,
    thomas_field,
)
from lpc.systems.starts import F1_STARTS, check_starts


@dataclass(frozen=True)
class SystemSpec:
    """Hold the static description of one dynamical system.

    Attributes
    ----------
    name : str
        Identifier, such as ``"lorenz63"``.
    field_fn : VectorField
        Vector field ``f(state, params)``.
    params : dict[str, float]
        Nominal parameters. The ground truth uses them.
    dim : int
        State dimension ``m``.
    observed_index : int
        Index of the observed coordinate. The observation is
        ``h(s) = s[observed_index]``.
    initial_state : tuple[float, ...]
        Initial condition before the *burn-in*: the start of the orbit that
        is discarded, so that the state settles onto the attractor.
    max_dt : float
        Largest permitted RK4 step (natural time units).
    orbit_bound : float or None
        Bound ``B`` on ``|s[0]|`` for every simulated orbit (natural units of
        ``s[0]``). The guards refuse an orbit with a non-finite coordinate or
        with ``|s[0]| > B``. Every guard refuses None with ``ValueError``, so
        a spec without a bound is never unguarded. The bound is on the first
        coordinate only, because ``z`` exceeds ``B`` on the Lorenz-63 and Chua
        attractors. See DEC-0017 Q1 (diverging orbit refuses the run) in
        docs/agent/records/decisions.md.
    lyapunov_steps : int
        Number of averaging steps of the Benettin estimate of the largest
        Lyapunov exponent (``lyapunov_cache.lyapunov_record``). The default 100
        000 is the value of the three frozen systems. An extension system can
        need a longer run for a standard error of about 1%.
    estimator_starts : tuple[str, ...]
        Starts of the LM refinement of the state estimator
        (``estimator.StateEstimator.starts``). The refinement runs from each
        start and keeps the lowest final cost. Ties go to the network start.
        The default ``("network",)`` compiles the unchanged estimator of the
        frozen pipeline. ``F1_STARTS`` is the two-start fix and ``F2_STARTS``
        the three-start fix. Only the extension systems S2, S4, S5 and S6 use
        the two-start fix.
    """

    name: str
    field_fn: VectorField
    params: dict[str, float]
    dim: int
    observed_index: int
    initial_state: tuple[float, ...]
    max_dt: float
    orbit_bound: float | None = None
    lyapunov_steps: int = 100_000
    estimator_starts: tuple[str, ...] = ("network",)

    def __post_init__(self) -> None:
        """Refuse an invalid ``estimator_starts``.

        Raises
        ------
        ValueError
            If ``check_starts`` refuses ``estimator_starts``.
        """
        check_starts(self.estimator_starts)


SYSTEMS: dict[str, SystemSpec] = {
    "lorenz63": SystemSpec(
        name="lorenz63",
        field_fn=lorenz63_field,
        params={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 1.0, 1.0),
        max_dt=0.01,
        orbit_bound=40.0,
    ),
    "rossler": SystemSpec(
        name="rossler",
        field_fn=rossler_field,
        params={"a": 0.2, "b": 0.2, "c": 5.7},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 1.0, 0.0),
        max_dt=0.04,
        orbit_bound=25.0,
    ),
    "chua": SystemSpec(
        name="chua",
        field_fn=chua_field,
        params={"alpha": 15.6, "beta": 28.0, "m0": -1.143, "m1": -0.714},
        dim=3,
        observed_index=0,
        initial_state=(0.7, 0.0, 0.0),
        max_dt=0.005,
        orbit_bound=3.0,
    ),
    # Extension systems S1 to S3. They are exploratory and outside V3_SYSTEMS
    # and every preset. The values come from section 0 of
    # docs/agent/notes/2026-10-20-math-extension-specs.md. For S1, section 11
    # of docs/agent/notes/2026-10-20-math-extension-specs-2.md gives the
    # step: RK4 is stable only for h |x| < 2.785, and |x| reaches 304. Thus
    # max_dt = 0.005 is stable to |x| = 563, and the bound 460 is below that
    # limit. S2 uses the two-start fix. S1 and S3 keep the network start.
    "rossler_hyper": SystemSpec(
        name="rossler_hyper",
        field_fn=rossler_hyper_field,
        params={"a": 0.25, "b": 3.0, "c": 0.5, "d": 0.05},
        dim=4,
        observed_index=0,
        initial_state=(-10.0, -6.0, 0.0, 10.0),
        max_dt=0.005,
        orbit_bound=460.0,
        lyapunov_steps=2_000_000,
    ),
    "lorenz63_r166": SystemSpec(
        name="lorenz63_r166",
        field_fn=lorenz63_field,
        params={"sigma": 10.0, "rho": 166.1, "beta": 8.0 / 3.0},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 1.0, 1.0),
        max_dt=0.002,
        orbit_bound=185.0,
        lyapunov_steps=4_000_000,
        estimator_starts=F1_STARTS,
    ),
    "rossler_z": SystemSpec(
        name="rossler_z",
        field_fn=rossler_zfirst_field,
        params={"a": 0.2, "b": 0.2, "c": 5.7},
        dim=3,
        observed_index=0,
        initial_state=(0.0, 1.0, 1.0),
        max_dt=0.04,
        orbit_bound=50.0,
        lyapunov_steps=1_000_000,
    ),
    # Extension systems S4 to S6, from sections 0 and 12 of
    # docs/agent/notes/2026-10-20-math-extension-specs-2.md. All three use the
    # two-start fix.
    "hindmarsh_rose": SystemSpec(
        name="hindmarsh_rose",
        field_fn=hindmarsh_rose_field,
        params={
            "a": 0.49,
            "b": 1.0,
            "c": 0.0322,
            "d": 1.0,
            "s": 1.0,
            "tx": 0.03,
            "tz": 0.8,
        },
        dim=3,
        observed_index=0,
        initial_state=(0.1, 0.1, 0.1),
        max_dt=0.0025,
        orbit_bound=5.0,
        lyapunov_steps=2_000_000,
        estimator_starts=F1_STARTS,
    ),
    "hyper_jha": SystemSpec(
        name="hyper_jha",
        field_fn=hyper_jha_field,
        params={"a": 10.0, "b": 28.0, "c": 2.667, "d": 1.3},
        dim=4,
        observed_index=0,
        initial_state=(1.0, 1.0, 1.0, 1.0),
        max_dt=0.0025,
        orbit_bound=80.0,
        lyapunov_steps=2_000_000,
        estimator_starts=F1_STARTS,
    ),
    "lorenz96_4": SystemSpec(
        name="lorenz96_4",
        field_fn=lorenz96_ring_field,
        params={"F": 20.0},
        dim=4,
        observed_index=0,
        initial_state=(20.0, 20.01, 20.0, 20.0),
        max_dt=0.005,
        orbit_bound=60.0,
        lyapunov_steps=1_000_000,
        estimator_starts=F1_STARTS,
    ),
    # The next two are in UNSCREENED_SYSTEMS.
    "lorenz84": SystemSpec(
        name="lorenz84",
        field_fn=lorenz84_field,
        params={"a": 0.25, "b": 4.0, "F": 8.0, "G": 1.0},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 1.0, 1.0),
        max_dt=0.01,
        orbit_bound=5.0,
        lyapunov_steps=1_000_000,
        estimator_starts=F1_STARTS,
    ),
    # |x| <= 1 / b = 5.56 on the attractor, because |sin| <= 1.
    "thomas": SystemSpec(
        name="thomas",
        field_fn=thomas_field,
        params={"b": 0.18},
        dim=3,
        observed_index=0,
        initial_state=(1.0, 0.0, 0.5),
        max_dt=0.05,
        orbit_bound=6.0,
        lyapunov_steps=1_000_000,
        estimator_starts=F1_STARTS,
    ),
}


UNSCREENED_SYSTEMS = ("lorenz84", "thomas")
"""Systems that the exploratory tools refuse.

They test methods version 4 on systems that did not help to choose it. So
nobody may see its conditions on them before the sealed run.
"""
