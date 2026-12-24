"""Compute the gain and the alignment of a starting error."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import (
    ScreenSettings,
    make_stepper,
    real_type,
    two_sum,
)
from lpc.randomness import make_rng
from lpc.signal.context import SystemContext

CPU_FLAG: str = "--xla_cpu_experimental_ynn_fusion_type="
"""XLA flag that turns off a faulty fusion on the CPU (``check_device``)."""

FIT_STEPS: int = 20
"""Number of Levenberg-Marquardt iterations of the state fit."""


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
    # The newest reading comes first, as in ``delay_vectors.delay_vectors``.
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


def rms(errors: np.ndarray) -> np.ndarray:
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
