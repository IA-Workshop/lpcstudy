"""Run the NGRC forecaster forward on the JAX device, in float64.

The next-generation reservoir computing (NGRC) forecaster is the benchmark
of the hybrid. ``ngrc.py`` computes with NumPy, so it stays on the CPU even in
a run that holds the GPU. More than 99 % of its time is the rollout, not the
fit. ``rollout_device`` replaces ``ngrc.rollout`` there. It takes the same
arguments and the same fitted model, so the weights do not change.

Two properties keep the numbers close to those of ``ngrc.rollout``:

* Each feature is a product with one factor for each tap. This module forms
  the products in the same order as ``ngrc.feature_map``, so each feature is
  rounded in the same way.
* The arithmetic is float64. Only the sum over the features has a different
  order.

The speed comes from the device, and from the *prefix table*. Features that
have the same exponents in their first taps share that part of the product.

A rollout amplifies rounding, because the system is chaotic. Thus a comparison
of two complete rollouts has no fixed tolerance. ``step_bound`` gives one for a
single step: from the same window, the two codes differ by less than a computed
rounding bound. ``step_ratio`` applies it to each step of a rollout.
"""

from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from lpcstudy.rq5.ngrc import (
    NgrcModel,
    _exponents,
    _tap_index,
    _uses_constant,
    rollout,
)

jax.config.update("jax_enable_x64", True)

ROWS: int = 12_000
"""Largest number of rollouts in one call of the compiled function.

At 2002 features and float64, one feature table then needs 0.2 GB."""


@lru_cache(maxsize=32)
def prefix_table(
    inputs: int, degree: int, odd_only: bool, constant: bool
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Return how to build the feature products one input at a time.

    Level ``j`` lists the unique exponents of the inputs ``0..j``. Each
    entry is the product of an entry of level ``j - 1`` (its *parent*) and
    one power of input ``j``.

    Returns
    -------
    tuple
        For each input, the parent positions and the exponents of the
        entries. The last level has the features, in the column order of
        ``ngrc.feature_map``.
    """
    table = _exponents(inputs, degree, odd_only, constant)
    levels = []
    entries = [tuple(int(v) for v in row) for row in table]
    for column in range(inputs - 1, -1, -1):
        parents = list(dict.fromkeys(entry[:column] for entry in entries))
        position = {prefix: i for i, prefix in enumerate(parents)}
        levels.append(
            (
                tuple(position[entry[:column]] for entry in entries),
                tuple(entry[column] for entry in entries),
            )
        )
        entries = parents
    return tuple(reversed(levels))


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _run(levels, basis, degree, taps_at, n_steps, state, weights, bias):
    """Advance rescaled windows ``(n, W, d)`` by ``n_steps`` steps."""
    plan = [(np.asarray(p), np.asarray(e)) for p, e in levels]

    def features(taps: jnp.ndarray) -> jnp.ndarray:
        """Return the features ``(n, F)`` of the taps ``(n, k d)``."""
        powers = [jnp.ones_like(taps), taps]
        for _ in range(2, degree + 1):
            if basis == "monomial":
                powers.append(powers[-1] * taps)
            else:
                # Chebyshev recurrence: T_n = 2 x T_(n-1) - T_(n-2).
                powers.append(2.0 * taps * powers[-1] - powers[-2])
        table = jnp.stack(powers, axis=-1)
        out = jnp.ones((taps.shape[0], 1), taps.dtype)
        for column, (parents, exponents) in enumerate(plan):
            out = out[:, parents] * table[:, column, exponents]
        return out

    def step(window: jnp.ndarray, _):
        """Predict one step and move the window."""
        taps = window[:, list(taps_at), :].reshape(window.shape[0], -1)
        new = window[:, -1, :] + (features(taps) @ weights + bias)
        window = jnp.concatenate([window[:, 1:], new[:, None, :]], axis=1)
        return window, new

    return jax.lax.scan(step, state, None, length=n_steps)[1]


def rollout_device(
    model: NgrcModel, windows: np.ndarray, n_steps: int
) -> np.ndarray:
    """Run the model forward on the JAX device, with no clamping.

    The parameters, the result and the errors are those of
    ``ngrc.rollout``. A rollout that diverges gives inf or NaN, which the
    callers count.
    """
    config = model.config
    look = config.lookback
    array = np.asarray(windows, dtype=np.float64)
    if not model.vector:
        array = array[..., None]
    if array.shape[-1] != model.dim:
        raise ValueError(
            f"windows have {array.shape[-1]} components, model has {model.dim}"
        )
    if array.shape[-2] < look:
        raise ValueError(
            f"window of {array.shape[-2]} is shorter than lookback {look}"
        )
    lead = array.shape[:-2]
    state = ((array[..., -look:, :] - model.center) / model.halfwidth).reshape(
        -1, look, model.dim
    )
    levels = prefix_table(
        config.k * model.dim,
        config.degree,
        config.odd_only,
        _uses_constant(config),
    )
    taps_at = tuple(int(i) for i in _tap_index(config))
    out = np.empty((state.shape[0], n_steps, model.dim))
    for first in range(0, state.shape[0], ROWS):
        part = state[first : first + ROWS]
        path = _run(
            levels,
            config.basis,
            config.degree,
            taps_at,
            n_steps,
            jnp.asarray(part),
            jnp.asarray(model.weights),
            jnp.asarray(model.intercept),
        )
        out[first : first + ROWS] = np.asarray(path).swapaxes(0, 1)
    result = (out * model.halfwidth + model.center).reshape(
        lead + (n_steps, model.dim)
    )
    return result if model.vector else result[..., 0]


def step_bound(model: NgrcModel, windows: np.ndarray) -> np.ndarray:
    """Bound the rounding difference of two computations of one step.

    Let ``u`` be the unit roundoff, ``F`` the number of features and ``m``
    the degree. Each code computes the exact step with an error below
    ``gamma M``. Here ``M`` is the step with each term replaced by its
    absolute value (the *majorant*), and ``gamma = (F + 8 m + k d + 10) u``
    counts the roundings: ``F`` for the sum, ``8 m`` for the rescaling and the
    powers, ``k d`` for the products, and 10 for the rest. Two codes thus
    differ by less than ``2 gamma M``. See Higham, *Accuracy and Stability of
    Numerical Algorithms*, 2nd ed., section 3.1, for the sum and the products.

    Parameters
    ----------
    model : NgrcModel
        Fitted scalar model.
    windows : np.ndarray
        Windows ``(n, W)``.

    Returns
    -------
    np.ndarray
        Bound for each window, ``(n,)``, in series units.
    """
    config = model.config
    if model.vector:
        raise ValueError("step_bound is for a scalar series")
    center, half = abs(model.center[0]), model.halfwidth[0]
    look = np.abs(np.asarray(windows)[:, -config.lookback :])
    size = (look + center) / half
    taps = size[:, _tap_index(config)]
    power = np.ones(taps.shape + (config.degree + 1,))
    power[..., 1] = taps
    for order in range(2, config.degree + 1):
        if config.basis == "monomial":
            power[..., order] = taps * power[..., order - 1]
        else:
            power[..., order] = (
                2.0 * taps * power[..., order - 1] + power[..., order - 2]
            )
    table = _exponents(
        config.k, config.degree, config.odd_only, _uses_constant(config)
    )
    features = np.ones((len(taps), len(table)))
    for column in range(config.k):
        features *= power[:, column, :][:, table[:, column]]
    step = features @ np.abs(model.weights[:, 0])
    step += size[:, -1] + abs(model.intercept[0])
    count = len(table) + 8 * config.degree + config.k + 10
    unit = np.finfo(np.float64).eps / 2
    return 2.0 * count * unit * (step * half + center)


def step_ratio(
    model: NgrcModel, windows: np.ndarray, path: np.ndarray
) -> tuple[float, int]:
    """Compare each step of a rollout with one step of ``ngrc.rollout``.

    Each step starts from the window that the rollout itself had there. Thus
    the comparison does not depend on the growth of earlier differences.

    Parameters
    ----------
    model : NgrcModel
        Fitted scalar model.
    windows : np.ndarray
        Start windows ``(n, W)``.
    path : np.ndarray
        Rollout from these windows, ``(n, steps)``.

    Returns
    -------
    tuple[float, int]
        The largest ratio of the difference to ``step_bound``, and the number
        of steps left out because the window or a value is not finite. A
        ratio of at most 1 means that rounding explains every difference.
    """
    look = model.config.lookback
    joined = np.concatenate([windows[:, -look:], path], axis=1)
    starts = np.lib.stride_tricks.sliding_window_view(joined, look, axis=1)
    starts = starts[:, :-1].reshape(-1, look)
    values = path.reshape(-1)
    reference = rollout(model, starts, 1)[:, 0]
    with np.errstate(all="ignore"):
        ratio = np.abs(values - reference) / step_bound(model, starts)
    usable = np.isfinite(ratio) & np.isfinite(values)
    if not usable.any():
        raise ValueError("the rollout has no finite step")
    return float(ratio[usable].max()), int((~usable).sum())
