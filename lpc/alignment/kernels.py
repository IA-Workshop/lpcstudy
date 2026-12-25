"""Compute the gain and the alignment of a starting error."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import (
    ScreenSettings,
    Stepper,
    make_stepper,
    real_type,
    two_sum,
)
from lpc.randomness import make_rng
from lpc.signal.model import SignalModel

CPU_FLAG: str = "--xla_cpu_experimental_ynn_fusion_type="
"""XLA flag that turns off a faulty fusion on the CPU (``check_device``)."""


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
            f"XLA_FLAGS={CPU_FLAG} before the start"
        )


def factor_columns(
    matrix: jnp.ndarray, rhs: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``R^{-1}`` and the least-squares solution of ``matrix x = rhs``.

    The method is modified Gram-Schmidt on the augmented matrix
    ``[matrix, rhs]``, which is backward stable for least squares (Bjorck
    1967). The loops run in Python over the few columns, so the compiled code
    has no library call and no data-dependent order.

    ``matrix`` has the shape ``(k, m)`` with ``k >= m`` and full rank. A
    rank-deficient matrix gives non-finite values, which the callers count.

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
    r_inv = _invert_upper(upper)
    return r_inv, r_inv @ jnp.stack(coefficients)


def _invert_upper(upper: list[list[jnp.ndarray]]) -> jnp.ndarray:
    """Invert an upper triangular matrix by back substitution."""
    size = len(upper)
    zero = jnp.zeros((), upper[0][0].dtype)
    inverse = [[zero] * size for _ in range(size)]
    for j in range(size):
        inverse[j][j] = 1.0 / upper[j][j]
        for i in range(j - 1, -1, -1):
            total = sum(
                upper[i][k] * inverse[k][j] for k in range(i + 1, j + 1)
            )
            inverse[i][j] = -total / upper[i][i]
    return jnp.stack([jnp.stack(row) for row in inverse])


class Kernels(NamedTuple):
    """Hold the compiled batch functions of one system and precision.

    Attributes
    ----------
    paths : Callable
        Window-start states ``(n, m)`` to normalized observations at the
        horizons ``0..H_max`` after the window end, ``(n, H_max + 1)``.
    geometry : Callable
        Window-start states to the dictionary of ``_local_geometry``.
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


@dataclass(frozen=True)
class _Frame:
    """Hold the constants of one system in the arithmetic of the screen.

    ``whiten``, ``unwhiten`` and ``center`` change states to whitened states
    and back. ``readings`` holds the steps of the readings after the window
    start, newest first, as in ``delay_vectors.delay_vectors``. ``span`` is the
    length of the window and ``last`` the largest horizon (steps).
    ``fit_steps`` is the number of iterations of the state fit.
    """

    ctx: SignalModel
    stepper: Stepper
    real: jnp.dtype
    whiten: jnp.ndarray
    unwhiten: jnp.ndarray
    center: jnp.ndarray
    readings: np.ndarray
    span: int
    last: int
    fit_steps: int


def make_kernels(ctx: SignalModel, settings: ScreenSettings) -> Kernels:
    """Compile the batch functions of a screen."""
    frame = _make_frame(ctx, settings)

    def nearest(queries: jnp.ndarray, library: jnp.ndarray) -> jnp.ndarray:
        """Search the library for the analogs that start the fits."""
        return _find_nearest(queries, library, settings.starts)

    return Kernels(
        paths=jax.jit(jax.vmap(partial(_forecast_path, frame))),
        geometry=jax.jit(jax.vmap(partial(_local_geometry, frame))),
        fit=jax.jit(jax.vmap(partial(_fit_state, frame))),
        nearest=jax.jit(nearest),
    )


def _make_frame(ctx: SignalModel, settings: ScreenSettings) -> _Frame:
    """Convert the constants of a system to the working type."""
    real = real_type(settings.precision)
    return _Frame(
        ctx=ctx,
        stepper=make_stepper(ctx.spec, ctx.interval, settings.precision),
        real=real,
        whiten=jnp.asarray(ctx.whiten, real),
        unwhiten=jnp.asarray(ctx.unwhiten, real),
        center=jnp.asarray(ctx.state_mean, real),
        readings=ctx.history - ctx.delay * np.arange(ctx.embed_dim),
        span=ctx.history,
        last=settings.horizons[-1],
        fit_steps=settings.fit_steps,
    )


def _forecast_path(frame: _Frame, state: jnp.ndarray) -> jnp.ndarray:
    """Return the normalized forecast path of one window-start state."""
    return _observe(frame, state, frame.span + frame.last)[frame.span :]


def _observe(frame: _Frame, state: jnp.ndarray, steps: int) -> jnp.ndarray:
    """Return the normalized observations at steps ``0..steps``."""
    ctx, stepper = frame.ctx, frame.stepper
    index = ctx.spec.observed_index

    def body(stored, _):
        """Take one step and read the observation."""
        stored = stepper.step(stored)
        return stored, stepper.read(stored)[index]

    _, path = jax.lax.scan(body, stepper.lift(state), None, length=steps)
    first = state[index].astype(frame.real)
    return (jnp.concatenate([first[None], path]) - ctx.obs_mean) / ctx.obs_scale


def _carry_tangent(
    frame: _Frame, state: jnp.ndarray, tangent: jnp.ndarray, *, steps: int
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Move a state and its tangent, and return the observed rows too."""
    stepper, index = frame.stepper, frame.ctx.spec.observed_index
    jac = jax.jacfwd(stepper.plain)

    def body(carry, _):
        """Take one step of the state and of the tangent."""
        stored, tan = carry
        tan = jac(stepper.read(stored)) @ tan
        return (stepper.step(stored), tan), tan[index]

    (stored, last_tangent), rows = jax.lax.scan(
        body, (stepper.lift(state), tangent), None, length=steps
    )
    rows = jnp.concatenate([tangent[index][None], rows]) / frame.ctx.obs_scale
    return stepper.read(stored), last_tangent, rows


def _local_geometry(
    frame: _Frame, state: jnp.ndarray
) -> dict[str, jnp.ndarray]:
    """Return the local geometry of one window-start state.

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
    identity = jnp.eye(frame.ctx.spec.dim, dtype=frame.real)
    now, window, rows = _carry_tangent(frame, state, identity, steps=frame.span)
    _, _, ahead = _carry_tangent(frame, now, frame.unwhiten, steps=frame.last)
    unused = jnp.zeros(len(frame.readings), frame.real)
    root, _ = factor_columns(rows[frame.readings], unused)
    error = frame.whiten @ (window @ root)
    return {
        "observability": jnp.sqrt(jnp.sum(error**2)),
        "rows": ahead,
        "directional": jnp.sqrt(jnp.sum((ahead @ error) ** 2, axis=1)),
        "root": root,
    }


def _fit_state(
    frame: _Frame, target: jnp.ndarray, starts: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the state of the lowest cost and its accepted steps."""
    states, costs, accepted = jax.vmap(partial(_fit_start, frame), (None, 0))(
        target, starts
    )
    best = jnp.argmin(costs)
    return states[best], accepted[best]


def _fit_start(
    frame: _Frame, target: jnp.ndarray, start: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fit one start by damped least squares (Levenberg-Marquardt).

    The result is the state, its cost and the number of accepted steps.
    """

    def body(carry, _):
        """Try one damped step and keep it if the cost is lower."""
        u, cost, damping, accepted = carry
        change = _damped_step(frame, target, u, damping=damping)
        new_cost = _fit_cost(frame, target, u + change)
        better = new_cost < cost
        return (
            jnp.where(better, u + change, u),
            jnp.where(better, new_cost, cost),
            jnp.where(better, damping / 3.0, damping * 4.0),
            accepted + better,
        ), None

    u0 = frame.whiten @ (start - frame.center)
    damping = jnp.asarray(1e-3, frame.real)
    first = (u0, _fit_cost(frame, target, u0), damping, 0)
    (u, cost, _, accepted), _ = jax.lax.scan(
        body, first, None, length=frame.fit_steps
    )
    return frame.center + frame.unwhiten @ u, cost, accepted


def _fit_cost(
    frame: _Frame, target: jnp.ndarray, u: jnp.ndarray
) -> jnp.ndarray:
    """Return the squared residual, or infinity if it is not finite."""
    value = jnp.sum((target - _clean_reading(frame, u)) ** 2)
    return jnp.where(jnp.isfinite(value), value, jnp.inf)


def _damped_step(
    frame: _Frame, target: jnp.ndarray, u: jnp.ndarray, *, damping: jnp.ndarray
) -> jnp.ndarray:
    """Return the damped least-squares change of a whitened start state."""
    dim, real = frame.ctx.spec.dim, frame.real
    state = frame.center + frame.unwhiten @ u
    rows = _carry_tangent(frame, state, frame.unwhiten, steps=frame.span)[2]
    design = rows[frame.readings]
    weight = jnp.sqrt(damping * jnp.sum(design**2) / dim)
    residual = target - _clean_reading(frame, u)
    _, change = factor_columns(
        jnp.concatenate([design, weight * jnp.eye(dim, dtype=real)]),
        jnp.concatenate([residual, jnp.zeros(dim, real)]),
    )
    return change


def _clean_reading(frame: _Frame, u: jnp.ndarray) -> jnp.ndarray:
    """Return the noise-free delay vector of a whitened start state."""
    state = frame.center + frame.unwhiten @ u
    return _observe(frame, state, frame.span)[frame.readings]


def _find_nearest(
    queries: jnp.ndarray, library: jnp.ndarray, count: int
) -> jnp.ndarray:
    """Search the whole library. Subtract first, so that nothing cancels."""

    def one(query: jnp.ndarray) -> jnp.ndarray:
        """Return the nearest library rows of one query."""
        distance = jnp.sum((library - query) ** 2, axis=1)
        return jax.lax.top_k(-distance, count)[1]

    return jax.lax.map(one, queries, batch_size=256)


def rms(errors: np.ndarray) -> np.ndarray:
    """Return the root mean square over the noise draws (axis 0)."""
    return np.sqrt(np.mean(errors**2, axis=0))


def curvature_ratio(
    ctx: SignalModel,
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
    of squares over the axes, divided by the first-order error. ``rows`` is
    the local geometry of the window-start states ``old``.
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
