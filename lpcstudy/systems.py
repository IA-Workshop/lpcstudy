"""Define the chaotic systems, their flow maps and their Lyapunov exponents.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
compares the analog forecaster (CP) with the physics-based forecaster (PLP)
on three core systems: Lorenz-63, Rossler and Chua. *CP* (context
parroting) copies the future of the nearest past delay vector. *PLP*
(latent-state propagation) estimates the hidden state, then integrates the
known equations.

Each system is an ordinary differential equation (ODE) ``ds/dt = f(s)``.
The *flow map* moves a state forward by one observation interval. It uses
fixed-step RK4 (the classical fourth-order Runge-Kutta method), so
``jax.vmap`` can vectorize trajectories, tangent propagation and ensembles.

The *Lyapunov time* ``1 / lambda_max`` is the time in which small errors
grow by a factor of e. The observation interval of each system makes one
Lyapunov time equal to ``steps_per_lyapunov`` steps. The value 30 is the
``dysts`` convention of the Methods document.

The *orbit guard* refuses a run if a simulated orbit becomes non-finite or
leaves the attractor bound. The six *extension systems* S1 to S6 (phase H
of ROADMAP.md) are exploratory. They are outside ``statistics.V3_SYSTEMS``
and every preset.

``data.py`` builds the trajectories from these functions. ``dynamics.py``,
``oracle.py``, ``validation.py`` and the rest of the pipeline use
``make_flow_step`` for forecasts and tangent dynamics.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

# The study computes in float64 throughout.
jax.config.update("jax_enable_x64", True)

# A vector field f(state, params) that returns ds/dt.
VectorField = Callable[[jnp.ndarray, dict[str, float]], jnp.ndarray]


def lorenz63_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Evaluate the Lorenz-63 vector field.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Keys ``sigma``, ``rho``, ``beta``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z = state[0], state[1], state[2]
    return jnp.stack(
        [
            params["sigma"] * (y - x),
            x * (params["rho"] - z) - y,
            x * y - params["beta"] * z,
        ]
    )


def rossler_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Evaluate the Rossler vector field.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``c``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z = state[0], state[1], state[2]
    return jnp.stack(
        [
            -y - z,
            x + params["a"] * y,
            params["b"] + z * (x - params["c"]),
        ]
    )


def chua_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Evaluate the dimensionless Chua circuit with its piecewise-linear diode.

    The diode nonlinearity is
    ``f(x) = m1 x + (m0 - m1)(|x + 1| - |x - 1|) / 2``, with no smoothing.
    Its derivative exists everywhere except at the two breakpoints, a set of
    measure zero. Thus automatic differentiation gives the exact Jacobian
    almost everywhere.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Keys ``alpha``, ``beta``, ``m0``, ``m1``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z = state[0], state[1], state[2]
    diode = params["m1"] * x + 0.5 * (params["m0"] - params["m1"]) * (
        jnp.abs(x + 1.0) - jnp.abs(x - 1.0)
    )
    return jnp.stack(
        [
            params["alpha"] * (y - x - diode),
            x - y + z,
            -params["beta"] * y,
        ]
    )


def rossler_hyper_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate the hyperchaotic Rossler (1979) vector field (extension S1).

    The equations are ``x' = -y - z``, ``y' = x + a y + w``,
    ``z' = b + x z``, ``w' = -c z + d w``. The source is the researcher note
    of 2026-10-19, checked against Dysts ``HyperRossler``.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z, w)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``c``, ``d``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z, w = state[0], state[1], state[2], state[3]
    return jnp.stack(
        [
            -y - z,
            x + params["a"] * y + w,
            params["b"] + x * z,
            -params["c"] * z + params["d"] * w,
        ]
    )


def rossler_zfirst_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate the Rossler field with the state written as ``(z, x, y)``.

    This is extension S3: the registry Rossler system with its coordinates
    permuted. The observed coordinate (index 0) is the Rossler ``z``, so the
    orbit guard applies to ``z`` with no change to ``checked_bound``.
    The equations are ``z' = b + z (x - c)``, ``x' = -y - z``,
    ``y' = x + a y``.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(z, x, y)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``c``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state, in the order ``(z', x', y')``.
    """
    z, x, y = state[0], state[1], state[2]
    return jnp.stack(
        [
            params["b"] + z * (x - params["c"]),
            -y - z,
            x + params["a"] * y,
        ]
    )


def hindmarsh_rose_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate a Hindmarsh-Rose-type field in the Dysts form (extension S4).

    The field is ``x' = -x + (y + z - a x^3 + b x^2) / tx``,
    ``y' = -a x^3 - (d - b) x^2 + z``, ``z' = (-s x - z + c) / tz``.
    It is not claimed to be the standard Hindmarsh-Rose model. At
    ``tx = 0.03`` it is not shown to be a rescaling of that model. The source
    is Dysts ``HindmarshRose._rhs``, from the researcher note of 2026-10-20.
    Section 12 of docs/agent/notes/2026-10-20-math-extension-specs-2.md
    checks it term by term and by the divergence identity. Nobody read
    Marhl and Perc (2005).

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``c``, ``d``, ``s``, ``tx``, ``tz``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z = state[0], state[1], state[2]
    tx, tz = params["tx"], params["tz"]
    return jnp.stack(
        [
            -x
            + y / tx
            - params["a"] * x**3 / tx
            + params["b"] * x**2 / tx
            + z / tx,
            -params["a"] * x**3 - (params["d"] - params["b"]) * x**2 + z,
            (-params["s"] * x - z + params["c"]) / tz,
        ]
    )


def hyper_jha_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate the Dysts ``HyperJha`` vector field (extension S5).

    The equations are ``x' = a (y - x) + w``, ``y' = -x z + b x - y``,
    ``z' = x y - c z``, ``w' = -x z + d w``, from Dysts through the
    researcher notes of 2026-10-20. The divergence is ``-a - 1 - c + d``.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z, w)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``c``, ``d``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z, w = state[0], state[1], state[2], state[3]
    return jnp.stack(
        [
            params["a"] * (y - x) + w,
            -x * z + params["b"] * x - y,
            x * y - params["c"] * z,
            -x * z + params["d"] * w,
        ]
    )


def lorenz96_ring_field(
    state: jnp.ndarray, params: dict[str, float]
) -> jnp.ndarray:
    """Evaluate the cyclic Lorenz-96 field of any length (extension S6).

    The field is ``X_k' = (X_{k+1} - X_{k-2}) X_{k-1} - X_k + F``, with
    indices modulo the state length ``N``. The study uses it only with
    ``N = 4`` and ``F = 20``. The project scope excludes Lorenz-96 at
    ``N = 8`` (rule LPC.PC.1 in docs/agent/governance/project-constitution.md).
    That exclusion rests on ``N > D - 1``, which is false for ``N = 4``.
    The divergence is ``-N`` exactly.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(X_1, ..., X_N)``.
    params : dict[str, float]
        Key ``F``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    return (
        (jnp.roll(state, -1) - jnp.roll(state, 2)) * jnp.roll(state, 1)
        - state
        + params["F"]
    )


ESTIMATOR_STARTS: tuple[str, ...] = ("network", "pair", "continuation")
"""Known starts of the Levenberg-Marquardt (LM) refinement of the estimator.

* ``network``: the network estimate of the window-start state. This is the
  only start of the frozen pipeline.
* ``pair``: the whitened window-start state of the estimator training pair
  whose noise-free delay vector is nearest to the noisy input.
* ``continuation``: the network start refined on the ``m + 1`` oldest delay
  coordinates, then on one more coordinate at each stage.

The *two-start fix* and the *three-start fix* come from section 6 of
docs/agent/notes/2026-10-25-v7-diagnosis.md. The refinement runs from each
start and keeps the lowest final cost.
"""

SINGLE_START: tuple[str, ...] = ("network",)
"""Default starts: the network start only, as in the frozen pipeline."""

F1_STARTS: tuple[str, ...] = ("network", "pair")
"""Starts of the two-start fix: the network start and the nearest pair."""

F2_STARTS: tuple[str, ...] = ("network", "pair", "continuation")
"""Starts of the three-start fix (not used by default).

The two-start fix plus the window-continuation start.
"""


def check_starts(starts: tuple[str, ...]) -> tuple[str, ...]:
    """Make sure that a tuple of estimator starts is valid, and return it.

    Parameters
    ----------
    starts : tuple[str, ...]
        Names from ``ESTIMATOR_STARTS``. The first name is ``"network"``,
        because the first start wins ties. No name occurs twice.

    Returns
    -------
    tuple[str, ...]
        ``starts`` unchanged.

    Raises
    ------
    ValueError
        If ``starts`` is not a tuple, is empty, does not begin with
        ``"network"``, repeats a name or holds an unknown name.
    """
    if not isinstance(starts, tuple) or not starts:
        raise ValueError(f"starts must be a non-empty tuple, got {starts!r}")
    unknown = [name for name in starts if name not in ESTIMATOR_STARTS]
    if unknown:
        raise ValueError(
            f"unknown estimator starts {unknown}; known: {ESTIMATOR_STARTS}"
        )
    if starts[0] != "network":
        raise ValueError(f"the first start must be 'network', got {starts!r}")
    if len(set(starts)) != len(starts):
        raise ValueError(f"estimator starts repeat a name: {starts!r}")
    return starts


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
        Lyapunov exponent (``data.lyapunov_record``). The default 100 000 is
        the value of the three frozen systems. An extension system can need
        a longer run for a standard error of about 1%.
    estimator_starts : tuple[str, ...]
        Starts of the LM refinement of the state estimator
        (``estimation.StateEstimator.starts``). The refinement runs from each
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


def lorenz84_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Evaluate the Lorenz-84 model of the atmospheric circulation.

    The equations are ``x' = -y^2 - z^2 - a x + a F``,
    ``y' = x y - b x z - y + G``, ``z' = b x y + x z - z``. ``x`` is the
    strength of the westerly wind, and ``y`` and ``z`` are the phases of a
    large wave. The source is arXiv:2507.04921, equation 4. The divergence
    ``2 x - a - 2`` changes along the orbit.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Keys ``a``, ``b``, ``F``, ``G``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    x, y, z = state[0], state[1], state[2]
    a, b = params["a"], params["b"]
    return jnp.stack(
        [
            -y * y - z * z - a * x + a * params["F"],
            x * y - b * x * z - y + params["G"],
            b * x * y + x * z - z,
        ]
    )


def thomas_field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
    """Evaluate the cyclically symmetric system of Thomas.

    The equations are ``x' = sin(y) - b x``, ``y' = sin(z) - b y``,
    ``z' = sin(x) - b z``. The source is Thomas (1999), Int. J. Bifurc. Chaos
    9(10), 1889-1905, as quoted in arXiv:1810.06137. The divergence is
    ``-3 b``.

    Parameters
    ----------
    state : jnp.ndarray
        State ``(x, y, z)``.
    params : dict[str, float]
        Key ``b``.

    Returns
    -------
    jnp.ndarray
        Time derivative of the state.
    """
    return jnp.sin(jnp.roll(state, -1)) - params["b"] * state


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


def make_flow_step(
    spec: SystemSpec, params: dict[str, float], interval: float
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the flow map over one observation interval (fixed-step RK4).

    The interval is cut into equal substeps, none longer than
    ``spec.max_dt``, and one RK4 step is taken for each substep.

    Parameters
    ----------
    spec : SystemSpec
        System description (provides the vector field and ``max_dt``).
    params : dict[str, float]
        Parameters to integrate with (nominal or perturbed).
    interval : float
        Observation interval ``Delta`` in natural time units.

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        Pure function ``state -> Phi^Delta(state)``.
    """
    substeps = max(1, math.ceil(interval / spec.max_dt))
    dt = interval / substeps
    field_fn = spec.field_fn

    def rk4_step(state: jnp.ndarray) -> jnp.ndarray:
        """Take one classical RK4 step of length ``dt``."""
        k1 = field_fn(state, params)
        k2 = field_fn(state + 0.5 * dt * k1, params)
        k3 = field_fn(state + 0.5 * dt * k2, params)
        k4 = field_fn(state + dt * k3, params)
        return state + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def flow_step(state: jnp.ndarray) -> jnp.ndarray:
        """Take ``substeps`` RK4 steps, one observation interval."""
        return jax.lax.fori_loop(0, substeps, lambda _, s: rk4_step(s), state)

    return flow_step


def simulate_trajectory(
    step_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial: jnp.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Iterate a flow map and return the visited states.

    Parameters
    ----------
    step_fn : Callable
        Flow map over one observation interval.
    initial : jnp.ndarray
        Initial state.
    n_steps : int
        Number of states returned (the first is ``initial``).

    Returns
    -------
    np.ndarray
        Array of shape ``(n_steps, m)``.
    """

    def body(state, _):
        """Advance the state and emit the state before the step."""
        nxt = step_fn(state)
        return nxt, state

    _, states = jax.jit(lambda s: jax.lax.scan(body, s, None, length=n_steps))(
        jnp.asarray(initial, dtype=jnp.float64)
    )
    return np.asarray(states)


class OrbitDivergence(RuntimeError):
    """Signal that an orbit left the attractor bound or became non-finite.

    The run stops. A diverging orbit can give a finite, plausible Lyapunov
    exponent, and that exponent sets the time unit of the study. See
    DEC-0017 Q1 (diverging orbit refuses the run) in
    docs/agent/records/decisions.md.
    """


def checked_bound(spec: SystemSpec) -> float:
    """Return ``spec.orbit_bound`` after a check that the guards can use it.

    Raises
    ------
    ValueError
        If the bound is missing, not finite or not positive. Also if
        ``spec.observed_index`` is not 0: the bound is for the first
        coordinate, so a guard on another coordinate could pass a diverging
        orbit with no report.
    """
    bound = spec.orbit_bound
    if bound is None or not (math.isfinite(bound) and bound > 0.0):
        raise ValueError(
            f"orbit_bound of '{spec.name}' must be a positive finite float, "
            f"got {bound!r}: a spec without a bound is refused, never "
            "unguarded"
        )
    if spec.observed_index != 0:
        raise ValueError(
            f"observed_index of '{spec.name}' is {spec.observed_index}: the "
            "orbit bound applies to coordinate 0 only"
        )
    return float(bound)


def _refuse(
    spec: SystemSpec, orbit: str, largest: float, first: int
) -> OrbitDivergence:
    """Build the refusal error for one orbit.

    The message gives the system, the orbit, the first failing step, the
    largest ``|x|`` and the bound.
    """
    size = f"{largest:.17g}" if math.isfinite(largest) else "non-finite"
    return OrbitDivergence(
        f"orbit '{orbit}' of '{spec.name}' left the bound: first failing "
        f"step {first}, max|x| {size}, bound {spec.orbit_bound:g} "
        "(the start is step 0)"
    )


def guard_orbit(spec: SystemSpec, orbit: str, states: np.ndarray) -> float:
    """Accept an orbit only if all values are finite and ``|x| <= B``.

    The test is ``|states[:, 0]| <= B``. The bound is closed, so ``B``
    itself passes. The owner is to review this guard before the freeze,
    because it sets the time unit of the study.

    Parameters
    ----------
    spec : SystemSpec
        System description. ``spec.orbit_bound`` is ``B``.
    orbit : str
        Name of the orbit in the refusal message (``statistics``, ``main``,
        ``estimator``).
    states : np.ndarray
        Simulated orbit of shape ``(n, m)``, with ``n`` rows and ``m``
        coordinates. It includes the burn-in. Row 0 is the start.

    Returns
    -------
    float
        ``max_t |states[t, 0]|``, or NaN if a coordinate of a row is not
        finite.

    Raises
    ------
    OrbitDivergence
        If a row fails. The message names the first failing row.
    ValueError
        If the bound is unusable (see ``checked_bound``), or ``states`` has
        the wrong shape or no rows.
    """
    bound = checked_bound(spec)
    if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] != spec.dim:
        raise ValueError(
            f"orbit '{orbit}' of '{spec.name}': shape {states.shape} is not "
            f"(n >= 1, {spec.dim})"
        )
    finite = np.isfinite(states).all(axis=1)
    # NaN marks any non-finite coordinate.
    size = np.where(finite, np.abs(states[:, 0]), np.nan)
    failed = ~(finite & (size <= bound))
    # NaN propagates through max. The predicate above is the specification.
    largest = float(size.max())
    if failed.any():
        raise _refuse(spec, orbit, largest, int(np.argmax(failed)))
    return largest


def lyapunov_guarded(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> tuple[float, float]:
    """Estimate the largest Lyapunov exponent, with the orbit guard.

    Benettin's method follows small perturbations along the orbit. After
    each step, a QR factorization makes the directions orthonormal again.
    The exponent is the mean log growth rate of the first direction.

    The guard checks the states ``0 ... burn_in + n_steps - 1`` (the start
    is state 0) in the burn-in and the averaging loops. A state fails if
    ``not (all finite and |x| <= B)``. The state arithmetic is that of the
    unguarded loop, so the exponent is the same bit for bit on one CPU and
    XLA build. A regression test and the V4 check (v3, section 6) fix the
    XLA float path. The Jacobian at a NaN state can be finite, so the
    exponent alone cannot show a divergence. The owner is to review this
    guard before the freeze, because it sets the time unit of the study.

    Parameters
    ----------
    spec : SystemSpec
        System description (``orbit_bound`` is required).
    interval : float
        Step length used for tangent propagation (natural time units).
    n_steps : int
        Number of averaging steps.
    burn_in : int
        Number of steps discarded before averaging.

    Returns
    -------
    tuple[float, float]
        The exponent (per natural time unit), and ``max |x|`` over the
        checked states.

    Raises
    ------
    OrbitDivergence
        If the orbit fails the guard. The message gives the first failing
        step.
    ValueError
        If the bound is unusable (see ``SystemSpec.orbit_bound``).
    """
    bound = checked_bound(spec)
    step_fn = make_flow_step(spec, spec.params, interval)
    jac_fn = jax.jacfwd(step_fn)

    def check(state, index, largest, first):
        """Update the running max of ``|x|`` and the first failing index."""
        finite = jnp.all(jnp.isfinite(state))
        # NaN marks a non-finite state.
        size = jnp.where(finite, jnp.abs(state[0]), jnp.nan)
        bad = jnp.logical_not(finite & (size <= bound))
        return jnp.maximum(largest, size), jnp.where(
            (first < 0) & bad, index, first
        )

    def burn_body(index, carry):
        """Check one burn-in state, then advance it."""
        state, largest, first = carry
        largest, first = check(state, index, largest, first)
        return step_fn(state), largest, first

    state = jnp.asarray(spec.initial_state, dtype=jnp.float64)
    state, largest, first = jax.jit(
        lambda c: jax.lax.fori_loop(0, burn_in, burn_body, c)
    )(
        (
            state,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(-1, dtype=jnp.int64),
        )
    )

    def body(carry, _):
        """Check, propagate and re-orthonormalize one averaging step."""
        current, basis, index, largest, first = carry
        largest, first = check(current, index, largest, first)
        propagated = jac_fn(current) @ basis
        q_mat, r_mat = jnp.linalg.qr(propagated)
        signs = jnp.sign(jnp.diag(r_mat))
        q_mat = q_mat * signs
        log_growth = jnp.log(jnp.abs(jnp.diag(r_mat)))
        return (
            (step_fn(current), q_mat, index + 1, largest, first),
            log_growth[0],
        )

    basis = jnp.eye(spec.dim)
    (_, _, _, largest, first), growth = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, basis, jnp.asarray(burn_in, dtype=jnp.int64), largest, first))
    if int(first) >= 0:
        raise _refuse(spec, "lyapunov", float(largest), int(first))
    return float(jnp.sum(growth) / (n_steps * interval)), float(largest)


def estimate_lyapunov(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> float:
    """Return only the exponent of :func:`lyapunov_guarded`.

    The parameters are those of :func:`lyapunov_guarded`. The result is the
    largest Lyapunov exponent (per natural time unit).

    Raises
    ------
    OrbitDivergence
        If the orbit fails the guard, as in :func:`lyapunov_guarded`.
    ValueError
        If the bound is unusable (see ``checked_bound``).
    """
    return lyapunov_guarded(spec, interval, n_steps, burn_in)[0]


def lyapunov_spectrum(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> np.ndarray:
    """Estimate the full Lyapunov spectrum by Benettin's method.

    The loop is that of :func:`lyapunov_guarded`, but it averages the log
    growth of every direction, not only the first. The orbit guard checks
    only the averaging states, not the burn-in states.

    Parameters
    ----------
    spec : SystemSpec
        System description (``orbit_bound`` is required).
    interval : float
        Step length used for tangent propagation (natural time units).
    n_steps : int
        Number of averaging steps.
    burn_in : int
        Number of steps discarded before averaging.

    Returns
    -------
    np.ndarray
        Exponents per natural time unit, sorted from the largest, shape
        ``(spec.dim,)``.

    Raises
    ------
    OrbitDivergence
        If an averaging state is non-finite or has ``|x| > B``.
    ValueError
        If the bound is unusable (see ``checked_bound``).
    """
    bound = checked_bound(spec)
    step_fn = make_flow_step(spec, spec.params, interval)
    jac_fn = jax.jacfwd(step_fn)
    state = jnp.asarray(spec.initial_state, dtype=jnp.float64)

    def burn_body(_, current):
        """Advance one burn-in state."""
        return step_fn(current)

    state = jax.jit(lambda s: jax.lax.fori_loop(0, burn_in, burn_body, s))(
        state
    )

    def body(carry, _):
        """Propagate and re-orthonormalize one step, and emit its growth."""
        current, basis = carry
        q_mat, r_mat = jnp.linalg.qr(jac_fn(current) @ basis)
        q_mat = q_mat * jnp.sign(jnp.diag(r_mat))
        size = jnp.where(
            jnp.all(jnp.isfinite(current)), jnp.abs(current[0]), jnp.nan
        )
        return (step_fn(current), q_mat), (
            jnp.log(jnp.abs(jnp.diag(r_mat))),
            size,
        )

    _, (growth, sizes) = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, jnp.eye(spec.dim)))
    largest = float(jnp.max(sizes))
    if not largest <= bound:
        raise OrbitDivergence(
            f"{spec.name}: spectrum orbit max {largest!r} fails the bound "
            f"{bound:g}"
        )
    return np.sort(np.asarray(jnp.sum(growth, axis=0)) / (n_steps * interval))[
        ::-1
    ]


def kaplan_yorke(exponents: np.ndarray) -> float:
    """Return the Kaplan-Yorke dimension of a spectrum.

    The dimension is
    ``D_KY = j + (lambda_1 + ... + lambda_j) / |lambda_{j+1}|``, with ``j``
    the largest index whose partial sum is non-negative. If the first
    exponent is negative, the dimension is 0. If all partial sums are
    non-negative, the dimension is ``len(exponents)``.

    Parameters
    ----------
    exponents : np.ndarray
        Exponents, sorted from the largest (per natural time unit).

    Returns
    -------
    float
        The Kaplan-Yorke dimension (dimensionless).
    """
    sums = np.cumsum(exponents)
    if sums[0] < 0.0:
        return 0.0
    if sums[-1] >= 0.0:
        return float(len(exponents))
    j = int(np.max(np.nonzero(sums >= 0.0)[0])) + 1
    return j + float(sums[j - 1]) / abs(float(exponents[j]))
