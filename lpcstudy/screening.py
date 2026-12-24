"""Screen the local predictability conditions quickly, on a GPU or a CPU.

A *screen* is a small exploratory run that shows if an idea is worth a study
run. It uses development seeds only, and its numbers are never study results.
Finalists are run again in double precision.

The error of a forecast splits, to first order, into three factors::

    error(H) = eps * g_H * a_H

* ``eps`` is the size of the error of the start state (whitened units). For
  the physics-based forecaster (PLP) it is ``rho * nu``, with ``rho`` the
  noise level and ``nu`` the observability factor. For the analog forecaster
  (CP) it is the mismatch of the analog.
* ``g_H`` is the *gain*: the largest factor by which a small error of the
  start state grows in the observation after ``H`` steps.
* ``a_H`` is the *alignment*, from 0 to 1: the part of the gain that occurs,
  because the error does not lie along the most sensitive direction.

``screen_system`` measures how much of the state-to-state variation of the
log error each product explains, with no fitted coefficient except one
constant offset.

Precision
---------
The study computes in float64. A consumer GPU does float64 arithmetic at
1/64 of its float32 rate, so a screen can choose its arithmetic:

* ``double``: float64 throughout.
* ``single``: float32 throughout.
* ``paired``: each state is the unevaluated sum of two float32 numbers. The
  second number keeps what the addition of the RK4 increment rounds off
  (error-free ``two_sum``). The vector field stays in float32, and there is
  no float64 arithmetic on the device. This is the two-float state of Barad
  (2026), arXiv:2611.05365. RK4 adds an increment to the state, so the pair
  removes the part of the round-off that accumulates.

In all three modes the reference orbit is float64 on the CPU. Thus the modes
use the same states and noise, and their results can be compared state by
state. The least-squares fits use an orthogonal factorization of the Jacobian
``A``, not ``A^T A``, because the product squares the condition number. In
float32 that is the difference between a usable and an unusable ``nu`` at the
worst-observed states.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .data import SystemContext, make_rng
from .dynamics import growth_exponent
from .embedding import delay_vectors
from .systems import SystemSpec

PRECISIONS: tuple[str, ...] = ("double", "single", "paired")
"""The arithmetic modes of a screen (see the module docstring)."""

CPU_FLAG: str = "--xla_cpu_experimental_ynn_fusion_type="
"""XLA flag that turns off a faulty fusion on the CPU (``check_device``)."""

FIT_STEPS: int = 20
"""Number of Levenberg-Marquardt iterations of the state fit."""

SHARE_BAR: float = 0.05
"""Smallest share of the variance for which a condition counts as useful.

The exploratory test of 2026-12-24 fixed this value and the R^2 rule of
``alignment_rule`` before its runs."""


@dataclass(frozen=True)
class ScreenSettings:
    """Hold the size of a screen.

    Attributes
    ----------
    noise : float
        Noise level ``rho`` (fraction of ``sigma_x``).
    library : int
        Number of analogs in the library.
    draws : int
        Noise draws for each state.
    starts : int
        Number of nearest analogs whose states start the fit.
    horizons : tuple[int, ...]
        Forecast horizons (steps), in increasing order.
    precision : str
        One of ``PRECISIONS``.
    window : int
        Steps of the fit of the growth rate (30 steps = 1 Lyapunov time). If
        the last horizon is shorter, the fit uses the last horizon.
    """

    noise: float = 0.01
    library: int = 10_000
    draws: int = 16
    starts: int = 3
    horizons: tuple[int, ...] = (8, 15, 30, 60)
    precision: str = "paired"
    window: int = 30

    def __post_init__(self) -> None:
        """Refuse an unknown precision and an invalid size."""
        real_type(self.precision)
        if self.noise <= 0 or min(self.library, self.draws, self.starts) < 1:
            raise ValueError(
                "noise, library, draws and starts must be positive"
            )
        if not self.horizons or list(self.horizons) != sorted(
            set(self.horizons)
        ):
            raise ValueError("horizons must increase and not repeat")
        if self.horizons[0] < 1:
            raise ValueError("a horizon must be at least one step")


def real_type(precision: str) -> jnp.dtype:
    """Return the working type of one precision mode.

    Raises
    ------
    ValueError
        If ``precision`` is not in ``PRECISIONS``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} is not one of {PRECISIONS}")
    return jnp.float64 if precision == "double" else jnp.float32


def two_sum(a: jnp.ndarray, b: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the rounded sum of ``a`` and ``b``, and its exact error.

    The identity ``total + error == a + b`` is exact if the compiler keeps
    the order of the operations. ``check_device`` tests that on the device.
    """
    total = a + b
    part = total - a
    return total, (a - (total - part)) + (b - part)


@lru_cache(maxsize=1)
def check_device() -> None:
    """Make sure that this device and compiler give correct results.

    The check runs the two parts of a screen that a compiler can break, at a
    batch size above that of a screen's usual calls:

    * ``two_sum`` must satisfy its exact identity on 10 000 float32 sums. A
      compiler that reorders the operations removes the error term.
    * ``factor_columns`` must agree with ``numpy.linalg.pinv`` on 10 000
      random least-squares problems. On the CPU, jaxlib 0.11.2 returns NaN
      for it in batches of 4096 or more, unless ``CPU_FLAG`` is set. The
      fault is in a fused reduction (``ynn_fusion``) of the CPU compiler.

    Raises
    ------
    RuntimeError
        If one of the two checks fails.
    """
    rng = make_rng(0, "screen-device-check")
    a = rng.standard_normal(10_000).astype(np.float32)
    b = (1e-4 * rng.standard_normal(10_000)).astype(np.float32)
    total, error = map(np.asarray, jax.jit(two_sum)(a, b))
    # The sum of two float32 numbers of these sizes is exact in float64.
    exact = a.astype(np.float64) + b
    if not np.array_equal(total.astype(np.float64) + error, exact):
        raise RuntimeError("the compiler does not keep the error-free sum")
    matrix = rng.standard_normal((10_000, 10, 3))
    rhs = rng.standard_normal((10_000, 10))
    _, solution = jax.jit(jax.vmap(factor_columns))(matrix, rhs)
    reference = np.einsum("nij,nj->ni", np.linalg.pinv(matrix), rhs)
    # Random 10 x 3 matrices have a condition number below about 100, so
    # float64 agrees to about 1e-13. The bound only separates right from
    # wrong.
    if not np.max(np.abs(np.asarray(solution) - reference)) < 1e-9:
        raise RuntimeError(
            "the compiler gives wrong least-squares solutions; on a CPU, set "
            f"XLA_FLAGS={CPU_FLAG} before the start (tools/screen.py does)"
        )


class Stepper(NamedTuple):
    """Hold the arithmetic of one orbit step.

    Attributes
    ----------
    lift : Callable
        Makes the stored state from a state ``(m,)``.
    step : Callable
        Moves a stored state forward by one observation interval.
    read : Callable
        Returns the leading part of a stored state, shape ``(m,)``.
    plain : Callable
        The same flow map on a bare state, for derivatives.
    """

    lift: Callable
    step: Callable
    read: Callable
    plain: Callable


def make_stepper(spec: SystemSpec, interval: float, precision: str) -> Stepper:
    """Build the flow map over one observation interval in one arithmetic.

    The scheme is the fixed-step RK4 of ``systems.make_flow_step``, with the
    same substeps. In ``double`` the values are those of that function.
    """
    real = real_type(precision)
    substeps = max(1, math.ceil(interval / spec.max_dt))
    dt = interval / substeps

    def increment(state: jnp.ndarray) -> jnp.ndarray:
        """Return the RK4 increment of one substep."""
        k1 = spec.field_fn(state, spec.params)
        k2 = spec.field_fn(state + 0.5 * dt * k1, spec.params)
        k3 = spec.field_fn(state + 0.5 * dt * k2, spec.params)
        k4 = spec.field_fn(state + dt * k3, spec.params)
        return dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def repeat(substep: Callable) -> Callable:
        """Return ``substeps`` applications of ``substep``."""
        return lambda s: jax.lax.fori_loop(
            0, substeps, lambda _, c: substep(c), s
        )

    plain = repeat(lambda s: s + increment(s))
    if precision != "paired":
        return Stepper(lambda s: s.astype(real), plain, lambda s: s, plain)

    def pair_substep(pair):
        """Add one increment to a pair and make the pair normal again."""
        high, low = pair
        total, error = two_sum(high, increment(high))
        error = error + low
        new_high = total + error
        return new_high, error - (new_high - total)

    def lift(state: jnp.ndarray):
        """Split a state into a pair. A float32 state has a zero low part."""
        high = state.astype(real)
        return high, (state - high.astype(state.dtype)).astype(real)

    return Stepper(lift, repeat(pair_substep), lambda pair: pair[0], plain)


def factor_columns(
    matrix: jnp.ndarray, rhs: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``R^{-1}`` and the least-squares solution of ``matrix x = rhs``.

    The method is modified Gram-Schmidt on the augmented matrix
    ``[matrix, rhs]``, which is backward stable for least squares (Bjorck
    1967). The loops run in Python over the few columns, so the compiled code
    has no library call and no data-dependent order.

    Parameters
    ----------
    matrix : jnp.ndarray
        Shape ``(k, m)`` with ``k >= m`` and full rank. A rank-deficient
        matrix gives non-finite values, which the callers count.
    rhs : jnp.ndarray
        Shape ``(k,)``.

    Returns
    -------
    tuple[jnp.ndarray, jnp.ndarray]
        ``R^{-1}`` of the factorization ``matrix = Q R``, shape ``(m, m)``,
        and the solution, shape ``(m,)``. ``R^{-1} R^{-T}`` is
        ``(matrix^T matrix)^{-1}``.
    """
    size = matrix.shape[1]
    columns = [matrix[:, j] for j in range(size)]
    upper = [[jnp.zeros((), matrix.dtype)] * size for _ in range(size)]
    coefficients = []
    for i in range(size):
        upper[i][i] = jnp.sqrt(columns[i] @ columns[i])
        unit = columns[i] / upper[i][i]
        for j in range(i + 1, size):
            upper[i][j] = unit @ columns[j]
            columns[j] = columns[j] - upper[i][j] * unit
        coefficients.append(unit @ rhs)
        rhs = rhs - coefficients[i] * unit
    inverse = [[jnp.zeros((), matrix.dtype)] * size for _ in range(size)]
    for j in range(size):
        inverse[j][j] = 1.0 / upper[j][j]
        for i in range(j - 1, -1, -1):
            total = sum(
                upper[i][k] * inverse[k][j] for k in range(i + 1, j + 1)
            )
            inverse[i][j] = -total / upper[i][i]
    r_inv = jnp.stack([jnp.stack(row) for row in inverse])
    return r_inv, r_inv @ jnp.stack(coefficients)


class Kernels(NamedTuple):
    """Hold the compiled batch functions of one system and precision.

    Attributes
    ----------
    paths : Callable
        Window-start states ``(n, m)`` to normalized observations at the
        horizons ``0..H_max`` after the window end, ``(n, H_max + 1)``.
    geometry : Callable
        Window-start states to the dictionary of ``make_kernels``.
    fit : Callable
        Delay vectors ``(n, D)`` and start states ``(n, k, m)`` to the fitted
        window-start states ``(n, m)`` with the lowest cost of ``k`` starts,
        and the number of accepted steps of that fit ``(n,)``.
    nearest : Callable
        Delay vectors ``(n, D)`` and the library ``(L, D)`` to the indices of
        the nearest library vectors ``(n, k)``, nearest first.
    """

    paths: Callable
    geometry: Callable
    fit: Callable
    nearest: Callable


def make_kernels(ctx: SystemContext, settings: ScreenSettings) -> Kernels:
    """Compile the batch functions of a screen.

    The geometry function returns, for each state,

    * ``observability``: ``nu``, the root-mean-square whitened state error
      for unit reading noise;
    * ``rows``: the sensitivity ``Gamma_H`` of the observation at horizon
      ``H`` to the whitened state at the window end, ``(H_max + 1, m)``. Its
      norm is the gain ``g_H``;
    * ``directional``: the root-mean-square forecast error for unit reading
      noise, ``(H_max + 1,)``. It equals ``nu * g_H * a_H``;
    * ``root``: a square root ``Z`` of the covariance ``Z Z^T`` of the
      window-start state for unit reading noise, in physical units.
    """
    real = real_type(settings.precision)
    stepper = make_stepper(ctx.spec, ctx.interval, settings.precision)
    jac = jax.jacfwd(stepper.plain)
    span, size, dim = ctx.history, ctx.embed_dim, ctx.spec.dim
    last = settings.horizons[-1]
    index = ctx.spec.observed_index
    mean, scale = ctx.obs_mean, ctx.obs_scale
    whiten = jnp.asarray(ctx.whiten, real)
    unwhiten = jnp.asarray(ctx.unwhiten, real)
    center = jnp.asarray(ctx.state_mean, real)
    # The newest reading comes first, as in ``embedding.delay_vectors``.
    readings = span - ctx.delay * np.arange(size)

    def observe(state: jnp.ndarray, steps: int) -> jnp.ndarray:
        """Return the normalized observations at steps ``0..steps``."""

        def body(stored, _):
            """Take one step and read the observation."""
            stored = stepper.step(stored)
            return stored, stepper.read(stored)[index]

        _, path = jax.lax.scan(body, stepper.lift(state), None, length=steps)
        first = state[index].astype(real)
        return (jnp.concatenate([first[None], path]) - mean) / scale

    def carry_tangent(state: jnp.ndarray, tangent: jnp.ndarray, steps: int):
        """Move a state and its tangent; return the observed rows too."""

        def body(carry, _):
            """Take one step of the state and of the tangent."""
            stored, tan = carry
            tan = jac(stepper.read(stored)) @ tan
            return (stepper.step(stored), tan), tan[index]

        (stored, last_tangent), rows = jax.lax.scan(
            body, (stepper.lift(state), tangent), None, length=steps
        )
        rows = jnp.concatenate([tangent[index][None], rows]) / scale
        return stepper.read(stored), last_tangent, rows

    def geometry(state: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Return the local geometry of one window-start state."""
        now, window, rows = carry_tangent(state, jnp.eye(dim, dtype=real), span)
        _, _, ahead = carry_tangent(now, unwhiten, last)
        design = rows[readings]
        root, _ = factor_columns(design, jnp.zeros(size, real))
        error = whiten @ (window @ root)
        return {
            "observability": jnp.sqrt(jnp.sum(error**2)),
            "rows": ahead,
            "directional": jnp.sqrt(jnp.sum((ahead @ error) ** 2, axis=1)),
            "root": root,
        }

    def model(u: jnp.ndarray) -> jnp.ndarray:
        """Return the noise-free delay vector of a whitened start state."""
        return observe(center + unwhiten @ u, span)[readings]

    def design_of(u: jnp.ndarray) -> jnp.ndarray:
        """Return the Jacobian of ``model``."""
        return carry_tangent(center + unwhiten @ u, unwhiten, span)[2][readings]

    def fit_one(target: jnp.ndarray, start: jnp.ndarray):
        """Fit one start by damped least squares.

        The result is the state, its cost and the accepted steps.
        """

        def cost_of(u: jnp.ndarray) -> jnp.ndarray:
            """Return the squared residual, or infinity if not finite."""
            value = jnp.sum((target - model(u)) ** 2)
            return jnp.where(jnp.isfinite(value), value, jnp.inf)

        def body(carry, _):
            """Try one damped step and keep it if the cost is lower."""
            u, cost, damping, accepted = carry
            design = design_of(u)
            weight = jnp.sqrt(damping * jnp.sum(design**2) / dim)
            _, change = factor_columns(
                jnp.concatenate([design, weight * jnp.eye(dim, dtype=real)]),
                jnp.concatenate([target - model(u), jnp.zeros(dim, real)]),
            )
            new_cost = cost_of(u + change)
            better = new_cost < cost
            return (
                jnp.where(better, u + change, u),
                jnp.where(better, new_cost, cost),
                jnp.where(better, damping / 3.0, damping * 4.0),
                accepted + better,
            ), None

        u0 = whiten @ (start - center)
        first = (u0, cost_of(u0), jnp.asarray(1e-3, real), 0)
        (u, cost, _, accepted), _ = jax.lax.scan(
            body, first, None, length=FIT_STEPS
        )
        return center + unwhiten @ u, cost, accepted

    def fit(target: jnp.ndarray, starts: jnp.ndarray):
        """Return the state of the lowest cost and its accepted steps."""
        states, costs, accepted = jax.vmap(fit_one, (None, 0))(target, starts)
        best = jnp.argmin(costs)
        return states[best], accepted[best]

    def nearest(queries: jnp.ndarray, library: jnp.ndarray) -> jnp.ndarray:
        """Search the whole library; subtract first, so nothing cancels."""

        def one(query: jnp.ndarray) -> jnp.ndarray:
            """Return the nearest library rows of one query."""
            distance = jnp.sum((library - query) ** 2, axis=1)
            return jax.lax.top_k(-distance, settings.starts)[1]

        return jax.lax.map(one, queries, batch_size=256)

    def paths(state: jnp.ndarray) -> jnp.ndarray:
        """Return the normalized forecast path of one window-start state."""
        return observe(state, span + last)[span:]

    return Kernels(
        paths=jax.jit(jax.vmap(paths)),
        geometry=jax.jit(jax.vmap(geometry)),
        fit=jax.jit(jax.vmap(fit)),
        nearest=jax.jit(nearest),
    )


def explained_share(prediction: np.ndarray, target: np.ndarray) -> float:
    """Return the R^2 of a log prediction with slope 1 and a free offset.

    The value is negative if the prediction is worse than a constant.
    """
    return float(1.0 - np.var(target - prediction) / np.var(target))


def shapley_shares(
    factors: dict[str, np.ndarray], target: np.ndarray
) -> dict[str, float]:
    """Split the R^2 of a linear fit between its factors.

    The Shapley share of a factor is its mean gain in R^2 over all orders in
    which the factors can enter the fit. The shares add up to the R^2 of the
    fit with all factors.
    """

    def fit_r2(names: tuple[str, ...]) -> float:
        """Return the R^2 of the least-squares fit on the named factors."""
        design = np.column_stack(
            [np.ones(len(target)), *(factors[n] for n in names)]
        )
        residual = target - design @ np.linalg.lstsq(design, target)[0]
        return 1.0 - float(np.mean(residual**2) / np.var(target))

    shares = dict.fromkeys(factors, 0.0)
    orders = list(permutations(factors))
    for order in orders:
        before = 0.0
        for k, name in enumerate(order):
            after = fit_r2(order[: k + 1])
            shares[name] += (after - before) / len(orders)
            before = after
    return shares


def alignment_rule(cell: dict) -> bool:
    """Apply the fixed rule for one system and seed at one Lyapunov time.

    Alignment is useful if it raises the R^2 with no fitted coefficient for
    both forecasters, and if its Shapley share of the variation of the log
    error of PLP is at least ``SHARE_BAR``.
    """
    return bool(
        cell["physics"]["with_alignment"] > cell["physics"]["without"]
        and cell["analog"]["with_alignment"] > cell["analog"]["without"]
        and cell["physics"]["shares"]["alignment"] >= SHARE_BAR
    )


def gain_rule(cell: dict) -> bool:
    """Apply the fixed rule for the gain at the horizon.

    The study describes growth by one number for each state: the mean rate
    ``L`` over one Lyapunov time. The gain that it implies at ``H`` steps is
    ``exp(L H)``. The gain at the horizon ``g_H`` is useful if it gives a
    higher R^2 than ``exp(L H)`` for both forecasters, with no fitted
    coefficient, and if its Shapley share of the variation of the log error
    of PLP is at least ``SHARE_BAR``.
    """
    return bool(
        cell["physics"]["without"] > cell["physics"]["with_rate"]
        and cell["analog"]["without"] > cell["analog"]["with_rate"]
        and cell["physics"]["shares"]["gain"] >= SHARE_BAR
    )


def curvature_rule(cell: dict) -> bool:
    """Apply the fixed rule for the curvature.

    The curvature ``c`` is the second-order part of the PLP error over the
    first-order part. The two parts add in squares, so the predicted error
    grows by ``sqrt(1 + c^2)``. The curvature is useful if this factor raises
    the R^2 of PLP over the prediction with alignment, and if its Shapley
    share is at least ``SHARE_BAR``. The rule does not use CP, because ``c``
    is computed at the error size of PLP.
    """
    return bool(
        cell["physics"]["with_curvature"] > cell["physics"]["with_alignment"]
        and cell["physics"]["shares"]["curvature"] >= SHARE_BAR
    )


def screen_system(
    ctx: SystemContext, seed: int, settings: ScreenSettings, split: str = "test"
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run one screen and score the conditions.

    Parameters
    ----------
    ctx : SystemContext
        The system, with a library of at least ``settings.library`` states.
    seed : int
        Master seed of the reading noise.
    settings : ScreenSettings
        Size and precision of the screen.
    split : str
        The split of ``ctx`` that gives the evaluated states.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores, and the arrays for each state from which they come. The
        scores count the states that were dropped because a value was not
        finite or not positive.
    """
    check_device()
    real = real_type(settings.precision)
    kernels = make_kernels(ctx, settings)
    last, noise = settings.horizons[-1], settings.noise
    times = ctx.split_indices[split]
    truth = ctx.eval_clean[times[:, None] + np.arange(last + 1)]
    old = ctx.eval_states[times - ctx.history]
    library = ctx.library_admissible(settings.library, last)
    noisy = ctx.library_clean + noise * ctx.library_unit_noise
    keys = delay_vectors(noisy, library, ctx.delay, ctx.embed_dim)
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)

    # ``lift`` splits a float64 state into a pair. That transfer is the only
    # float64 value on the device in the paired mode.
    precise = jnp.float32 if settings.precision == "single" else jnp.float64
    rows = to_host(kernels.geometry(jnp.asarray(old, precise)))
    gain = np.linalg.norm(rows["rows"], axis=2)

    draw = make_rng(seed, ctx.spec.name, "screen-noise").standard_normal(
        (settings.draws, *clean.shape)
    )
    queries = (clean + noise * draw).reshape(-1, ctx.embed_dim)
    found = np.asarray(
        kernels.nearest(jnp.asarray(queries, real), jnp.asarray(keys, real))
    )
    starts = ctx.library_states[library[found] - ctx.history]
    fitted, accepted = kernels.fit(
        jnp.asarray(queries, real), jnp.asarray(starts, real)
    )
    shape = (settings.draws, len(times), -1)
    physics = np.asarray(kernels.paths(fitted), np.float64).reshape(shape)
    analog_time = library[found[:, 0]]
    analog = noisy[analog_time[:, None] + np.arange(last + 1)].reshape(shape)
    offset = (
        ctx.whiten_states(ctx.library_states[analog_time]).reshape(shape)
        - ctx.whiten_states(ctx.eval_states[times])[None]
    )
    # The same geometry at the estimate of the first draw. It uses no truth.
    guess = to_host(kernels.geometry(fitted[: len(times)]))

    lead = list(settings.horizons)
    arrays = {
        "physics_error": _rms(physics - truth)[:, lead],
        "analog_error": _rms(analog - truth)[:, lead],
        "observability": rows["observability"],
        "gain": gain[:, lead],
        "growth": growth_exponent(gain[:, 1:], min(settings.window, last)),
        "physics_directional": noise * rows["directional"][:, lead],
        "physics_directional_guess": noise * guess["directional"][:, lead],
        "mismatch": np.sqrt(np.mean(np.sum(offset**2, axis=2), axis=0)),
        "analog_directional": _rms(
            np.einsum("nhi,kni->knh", rows["rows"], offset)
        )[:, lead],
        "curvature": curvature_ratio(ctx, kernels, old, rows, noise, precise)[
            :, lead
        ],
    }
    scores = {
        "system": ctx.spec.name,
        "precision": settings.precision,
        "states": len(times),
        # A fit that never moved is a sign of a failure, not of a good start.
        "fits": int(len(queries)),
        "fits_without_step": int(np.sum(np.asarray(accepted) == 0)),
        "horizons": {
            str(h): _score(arrays, j, h, noise) for j, h in enumerate(lead)
        },
    }
    return scores, arrays


def to_host(values: dict[str, jnp.ndarray]) -> dict[str, np.ndarray]:
    """Copy device arrays to float64 arrays on the host."""
    return {k: np.asarray(v, np.float64) for k, v in values.items()}


def _rms(errors: np.ndarray) -> np.ndarray:
    """Return the root mean square over the noise draws (axis 0)."""
    return np.sqrt(np.mean(errors**2, axis=0))


def curvature_ratio(
    ctx: SystemContext,
    kernels: Kernels,
    old: np.ndarray,
    rows: dict[str, np.ndarray],
    noise: float,
    precise: jnp.dtype,
) -> np.ndarray:
    """Return the second-order part of the PLP error over the first-order part.

    For each principal axis ``d`` of the error of the window-start state, the
    second difference ``(f(s + d) + f(s - d) - 2 f(s)) / 2`` gives the
    second-order response at one standard deviation. The value is the root sum
    of squares over the axes, divided by the first-order error.
    """
    usable = np.isfinite(rows["root"]).all(axis=(1, 2))
    root = np.where(usable[:, None, None], rows["root"], 0.0)
    axes, sizes, _ = np.linalg.svd(noise * root)

    def forecast(states: np.ndarray) -> np.ndarray:
        """Return the forecast paths in float64 on the host."""
        return np.asarray(kernels.paths(jnp.asarray(states, precise)), float)

    base = forecast(old)
    total = np.zeros_like(base)
    for i in range(ctx.spec.dim):
        shift = axes[:, :, i] * sizes[:, i, None]
        total += (
            (forecast(old + shift) + forecast(old - shift) - 2 * base) / 2
        ) ** 2
    return np.sqrt(total) / (noise * rows["directional"])


def _score(
    arrays: dict[str, np.ndarray], j: int, horizon: int, noise: float
) -> dict:
    """Score both forecasters at horizon number ``j``, ``horizon`` steps."""
    gain = arrays["gain"][:, j]
    physics_size = noise * arrays["observability"] * gain
    analog_size = arrays["mismatch"] * gain
    implied = np.exp(arrays["growth"] * horizon)
    parts = {
        "physics_error": arrays["physics_error"][:, j],
        "analog_error": arrays["analog_error"][:, j],
        "observability": arrays["observability"],
        "gain": gain,
        "physics_size": physics_size,
        "physics_directional": arrays["physics_directional"][:, j],
        "guess": arrays["physics_directional_guess"][:, j],
        # The copied analog value carries the noise of its own reading.
        "analog_size": np.hypot(analog_size, noise),
        "analog_directional": np.hypot(
            arrays["analog_directional"][:, j], noise
        ),
        "alignment": arrays["physics_directional"][:, j] / physics_size,
        "curvature": arrays["curvature"][:, j],
        "physics_rate": noise * arrays["observability"] * implied,
        "analog_rate": np.hypot(arrays["mismatch"] * implied, noise),
    }
    parts["physics_curved"] = parts["physics_directional"] * np.sqrt(
        1.0 + parts["curvature"] ** 2
    )
    table = np.column_stack(list(parts.values()))
    keep = (np.isfinite(table) & (table > 0)).all(axis=1)
    logs = {k: np.log(v[keep]) for k, v in parts.items()}
    physics, analog = logs["physics_error"], logs["analog_error"]
    cell = {
        "dropped": int(np.sum(~keep)),
        "alignment_quantiles": [
            float(q)
            for q in np.quantile(np.exp(logs["alignment"]), [0.1, 0.5, 0.9])
        ],
        "curvature_median": float(np.median(np.exp(logs["curvature"]))),
        "physics": {
            "without": explained_share(logs["physics_size"], physics),
            "with_alignment": explained_share(
                logs["physics_directional"], physics
            ),
            "with_rate": explained_share(logs["physics_rate"], physics),
            "with_curvature": explained_share(logs["physics_curved"], physics),
            "with_alignment_at_estimate": explained_share(
                logs["guess"], physics
            ),
            "shares": shapley_shares(
                {
                    k: logs[k]
                    for k in ("observability", "gain", "alignment", "curvature")
                },
                physics,
            ),
        },
        "analog": {
            "without": explained_share(logs["analog_size"], analog),
            "with_alignment": explained_share(
                logs["analog_directional"], analog
            ),
            "with_rate": explained_share(logs["analog_rate"], analog),
        },
    }
    cell["alignment_useful"] = alignment_rule(cell)
    cell["gain_useful"] = gain_rule(cell)
    cell["curvature_useful"] = curvature_rule(cell)
    return cell
