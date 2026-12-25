"""Give the equations of ``dysts`` as JAX functions."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.util import find_spec, module_from_spec
from types import ModuleType

import jax.numpy as jnp
import numpy as np

from lpc.systems.catalog import SystemSpec
from lpc.systems.fields import VectorField


def load_flows() -> ModuleType:
    """Return a private copy of ``dysts.flows`` that computes with JAX.

    The equations use the names ``np``, ``min`` and ``max``. The copy binds
    them to the JAX functions, so JAX can trace and differentiate them. The
    installed module does not change.
    """
    spec = find_spec("dysts.flows")
    flows = module_from_spec(spec)
    spec.loader.exec_module(flows)
    flows.np, flows.min, flows.max = jnp, jnp.minimum, jnp.maximum
    return flows


def make_field(flows: ModuleType, name: str) -> VectorField:
    """Return the vector field ``f(state, params)`` of an autonomous system.

    A few systems of ``dysts`` read their parameters from the object. Their
    field accepts only the parameters of the collection.

    Args:
        flows: The module of ``load_flows``.
        name: Name of the system in ``dysts``.
    """
    system = getattr(flows, name)
    if "_rhs" not in vars(system):
        return _fixed_field(system())
    right_side = system._rhs

    def field(state: jnp.ndarray, params: Mapping[str, float]) -> jnp.ndarray:
        """Return the time derivative of the state."""
        rates = right_side(*state, 0.0, **params)
        return jnp.stack([jnp.asarray(rate, state.dtype) for rate in rates])

    return field


def _fixed_field(system: object) -> VectorField:
    """Return the field of a system that reads its own parameters."""
    own = {key: np.asarray(value) for key, value in system.params.items()}

    def field(state: jnp.ndarray, params: Mapping[str, float]) -> jnp.ndarray:
        """Return the time derivative of the state."""
        if any(not np.array_equal(own[key], params[key]) for key in own):
            raise ValueError("this system has fixed parameters")
        rates = system.rhs(state, 0.0)
        return jnp.stack([jnp.asarray(rate, state.dtype) for rate in rates])

    return field


def make_spec(flows: ModuleType, name: str, label: Mapping) -> SystemSpec:
    """Return the description of a system, with a provisional time step.

    The bound on the orbit is absent and the step is only a start value.
    ``numerics.check_system`` finds both.

    Args:
        flows: The module of ``load_flows``.
        name: Name of the system in ``dysts``.
        label: Labels of the system.
    """
    return SystemSpec(
        name=f"dysts_{name}",
        field_fn=make_field(flows, name),
        params={
            key: np.asarray(value, float)
            for key, value in (label["parameters"] or {}).items()
        },
        dim=label["embedding_dimension"],
        observed_index=0,
        initial_state=tuple(label["initial_conditions"]),
        max_dt=label["period"] / 100.0,
    )
