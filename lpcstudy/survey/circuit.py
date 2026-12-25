"""Simulate the one-transistor chaotic circuit of the public recordings.

The equations are number 4 of arXiv:2610.13388. The state is the voltages
``u1`` (common node) and ``u2`` (collector) in volts, and the currents ``ib``
(base branch) and ``ic`` (collector branch) in milliamperes. Time is in
microseconds, resistance in kilohms, capacitance in nanofarads and inductance
in millihenries, so no equation needs a conversion factor.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.systems.catalog import SystemSpec

BOARD = {
    "supply": 7.0,
    "r": 1.25,
    "c1": 0.220,
    "c2": 0.005,
    "l1": 0.015,
    "l2": 0.220,
    "gain": 200.0,
    "threshold": 0.6,
}
"""Values in the header of the recording at 7.00 V.

The header does not give ``c2``, ``gain`` and ``threshold``. They are the
values of the paper.
"""


@dataclass(frozen=True)
class WindowContext:
    """Hold the part of ``SystemContext`` that ``lpc.diagnosis`` reads."""

    spec: SystemSpec
    interval: float
    obs_mean: float
    obs_scale: float
    state_mean: np.ndarray
    whiten: np.ndarray
    unwhiten: np.ndarray

    def whiten_states(self, states: np.ndarray) -> np.ndarray:
        """Return whitened states (dimensionless), shape ``(n, m)``."""
        return (states - self.state_mean) @ self.whiten.T


def circuit_field(
    state: jnp.ndarray, params: Mapping[str, float]
) -> jnp.ndarray:
    """Return the time derivative of the circuit state (V/us, mA/us)."""
    u1, u2, ib, ic = state
    p = params
    transistor = (
        p["gain"] * jnp.maximum(ib, 0.0) * jnp.tanh(u2 / (2 * p["threshold"]))
    )
    return jnp.stack(
        [
            ((p["supply"] - u1) / p["r"] - ib - ic) / p["c1"],
            (ic - transistor) / p["c2"],
            (u1 - p["threshold"]) / p["l1"],
            (u1 - u2) / p["l2"],
        ]
    )


def resistive_base_field(
    state: jnp.ndarray, params: Mapping[str, float]
) -> jnp.ndarray:
    """Return the same derivative with a resistance in the base branch.

    The published model leaves this effect out. ``params["rb"]`` is in kilohms.
    """
    drop = params["rb"] * state[2] / params["l1"]
    return circuit_field(state, params).at[2].add(-drop)


def circuit_spec(params: Mapping[str, float], max_dt: float) -> SystemSpec:
    """Return the published circuit with the given step limit (us)."""
    return SystemSpec(
        name="circuit",
        field_fn=circuit_field,
        params=dict(params),
        dim=4,
        observed_index=0,
        initial_state=(0.7, 1.0, 0.5, 3.0),
        max_dt=max_dt,
        orbit_bound=10.0,
    )


def window_context(
    spec: SystemSpec, interval: float, orbit: np.ndarray
) -> WindowContext:
    """Return the units of a system from an orbit of it."""
    values, vectors = np.linalg.eigh(np.cov(orbit.T))
    signal = orbit[:, spec.observed_index]
    return WindowContext(
        spec=spec,
        interval=interval,
        obs_mean=float(signal.mean()),
        obs_scale=float(signal.std()),
        state_mean=orbit.mean(axis=0),
        whiten=vectors @ np.diag(values**-0.5) @ vectors.T,
        unwhiten=vectors @ np.diag(values**0.5) @ vectors.T,
    )
