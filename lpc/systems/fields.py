"""Write the equations of each chaotic system as a function ds/dt = f(s)."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp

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
