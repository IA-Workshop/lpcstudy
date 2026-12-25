"""Fit the state at the start of a delay window to the readings.

The fit minimizes ``||X_t - G'(u)||^2`` by Levenberg-Marquardt (LM) iterations,
a damped form of Gauss-Newton least squares. ``G'(u)`` is the noise-free delay
vector that the known model gives when it integrates forward from the whitened
window-start state ``u``. This *forward parametrization* needs no backward
integration.

* ``make_generator``: build ``G'``.
* ``make_refinement``: build the fit with a fixed number of iterations.
* ``make_continuation``: build the start that adds the readings one by one.

Two items are part of the algorithm, not data handling: the ``1e-12`` added to
the damping scale, and the accept-or-reject step. A non-finite candidate cost
becomes ``inf``, so the step is rejected. A non-finite Jacobian entry becomes 0.
The loop counts both for each estimate.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.observability import delay_map_forward
from lpc.signal.model import SignalModel
from lpc.state.settings import FitSettings


class Refinement(NamedTuple):
    """Hold the functions of the fit of one estimate, not batched.

    * ``refine(u0, target)`` returns ``(u_final, diagnostics)``.
    * ``trace(u0, target)`` returns ``(u_final, diagnostics, (u_k, c_k,
      accept_k))``: also the iterate, the carried cost and the accept flag of
      each iteration. Only tests call it, never the pipeline.
    * ``cost(u, target)`` is the squared residual.
    * ``generate(u)`` is the noise-free delay vector ``G'(u)``.
    """

    refine: Callable
    trace: Callable
    cost: Callable
    generate: Callable


class FitDiagnostics(NamedTuple):
    """Hold the diagnostics of one fit, as ``LMDiagnostics`` describes them."""

    residual: jnp.ndarray
    accepted: jnp.ndarray
    nonfinite_cost: jnp.ndarray
    nonfinite_jacobian: jnp.ndarray
    late_progress: jnp.ndarray


class _FitState(NamedTuple):
    """Hold the values that one LM iteration passes to the next."""

    u: jnp.ndarray
    cost: jnp.ndarray
    damping: jnp.ndarray
    accepted: jnp.ndarray
    bad_cost: jnp.ndarray
    bad_jacobian: jnp.ndarray
    late: jnp.ndarray
    iteration: jnp.ndarray


def make_generator(
    ctx: SignalModel, model_step: Callable
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build ``G'(u)``: a whitened window-start state to its delay vector.

    ``model_step`` is the flow map of the model. The delay vector has no noise
    and is in units of sigma_x.
    """
    root = jnp.asarray(ctx.unwhiten)
    mean = jnp.asarray(ctx.state_mean)
    forward = delay_map_forward(
        model_step,
        ctx.spec.observed_index,
        ctx.obs_mean,
        ctx.obs_scale,
        ctx.delay,
        ctx.embed_dim,
    )
    return lambda u: forward(mean + root @ u)


def make_refinement(
    generate: Callable, n_iter: int, settings: FitSettings = FitSettings()
) -> Refinement:
    """Build the fit of one estimate with ``n_iter`` LM iterations.

    ``refine`` and ``trace`` share one step, so they run the same arithmetic.
    """
    cost = _make_cost(generate)
    step = _make_step(
        generate,
        cost,
        first_late=max(0, n_iter - settings.late_window),
        late_decrease=settings.late_decrease,
    )

    def refine(
        u0: jnp.ndarray, target: jnp.ndarray
    ) -> tuple[jnp.ndarray, FitDiagnostics]:
        """Run the loop and return the final state and diagnostics."""
        state, _ = jax.lax.scan(
            lambda state, _: (step(state, target)[0], None),
            _first_state(u0, cost(u0, target), settings.start_damping),
            None,
            length=n_iter,
        )
        return state.u, _diagnose(state)

    def trace(
        u0: jnp.ndarray, target: jnp.ndarray
    ) -> tuple[jnp.ndarray, FitDiagnostics, tuple]:
        """Run the loop and also return the values of each iteration."""
        state, history = jax.lax.scan(
            lambda state, _: step(state, target),
            _first_state(u0, cost(u0, target), settings.start_damping),
            None,
            length=n_iter,
        )
        return state.u, _diagnose(state), history

    return Refinement(refine=refine, trace=trace, cost=cost, generate=generate)


def _make_cost(generate: Callable) -> Callable:
    """Build the cost: ``||target - G'(u)||^2``, or ``inf`` if not finite."""

    def cost(u: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
        """Return the squared residual of one state."""
        value = jnp.sum((target - generate(u)) ** 2)
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    return cost


def _make_step(
    generate: Callable,
    cost: Callable,
    *,
    first_late: int,
    late_decrease: float,
) -> Callable:
    """Build one LM iteration, which also updates the counters.

    The iterations from ``first_late`` on set ``late_progress``, if they
    lower the cost by more than the fraction ``late_decrease``.
    """
    jac = jax.jacfwd(generate)

    def step(state: _FitState, target: jnp.ndarray) -> tuple[_FitState, tuple]:
        """Try one damped Gauss-Newton step and keep it if it is better."""
        a_mat = jac(state.u)
        finite = jnp.isfinite(a_mat)
        a_mat = jnp.where(finite, a_mat, 0.0)
        normal = a_mat.T @ a_mat
        rhs = a_mat.T @ (target - generate(state.u))
        candidate = state.u + _solve_damped(normal, rhs, state.damping)
        new_cost = cost(candidate, target)
        accept = new_cost < state.cost
        new = _FitState(
            u=jnp.where(accept, candidate, state.u),
            cost=jnp.where(accept, new_cost, state.cost),
            damping=_next_damping(state.damping, accept),
            accepted=state.accepted + accept.astype(jnp.int32),
            bad_cost=state.bad_cost | jnp.isinf(new_cost),
            bad_jacobian=state.bad_jacobian | ~jnp.all(finite),
            late=jnp.where(
                accept
                & _is_material(state.cost, new_cost, late_decrease)
                & (state.iteration >= first_late),
                jnp.int32(1),
                state.late,
            ),
            iteration=state.iteration + 1,
        )
        return new, (new.u, new.cost, accept)

    return step


def _solve_damped(
    normal: jnp.ndarray, rhs: jnp.ndarray, damping: jnp.ndarray
) -> jnp.ndarray:
    """Solve the damped normal equations for the change of the state."""
    dim = rhs.shape[0]
    scale = jnp.trace(normal) / dim + 1e-12
    return jnp.linalg.solve(normal + damping * scale * jnp.eye(dim), rhs)


def _next_damping(damping: jnp.ndarray, accept: jnp.ndarray) -> jnp.ndarray:
    """Lower the damping after an accepted step, or increase it."""
    return jnp.where(accept, damping / 3.0, damping * 4.0)


def _is_material(
    old_cost: jnp.ndarray, new_cost: jnp.ndarray, fraction: float
) -> jnp.ndarray:
    """Tell if a decrease of the cost is more than ``fraction`` of it.

    A decrease from an infinite cost (a non-finite start) is material. It needs
    its own term, because ``inf - c > 1e-6 inf`` is False in floating point.
    """
    return (old_cost - new_cost > fraction * old_cost) | jnp.isinf(old_cost)


def _first_state(
    u0: jnp.ndarray, cost: jnp.ndarray, damping: float
) -> _FitState:
    """Return the values before the first iteration."""
    return _FitState(
        u=u0,
        cost=cost,
        damping=damping,
        accepted=jnp.int32(0),
        bad_cost=jnp.isinf(cost),
        bad_jacobian=jnp.bool_(False),
        late=jnp.int32(0),
        iteration=jnp.int32(0),
    )


def _diagnose(state: _FitState) -> FitDiagnostics:
    """Return the diagnostics of the final values."""
    return FitDiagnostics(
        residual=state.cost,
        accepted=state.accepted,
        nonfinite_cost=state.bad_cost,
        nonfinite_jacobian=state.bad_jacobian,
        late_progress=state.late,
    )


def make_continuation(
    generate: Callable,
    ctx: SignalModel,
    settings: FitSettings = FitSettings(),
) -> Callable:
    """Build the window-continuation start for one estimate.

    From a start ``u0``, the function fits only the ``j`` oldest readings, for
    ``j = m + 1, ..., D - 1`` in turn. ``m`` is the number of state components
    and ``D`` the number of readings. If ``D <= m + 1``, there is no stage and
    the result is ``u0``.

    Returns
    -------
    Callable
        ``settle(u0, target) -> (u, nonfinite_cost, nonfinite_jacobian)``. A
        flag is True if the event occurred in at least one stage.
    """
    size, dim = ctx.embed_dim, ctx.unwhiten.shape[1]
    # X_t[k] observes the window start advanced by (D - 1 - k) tau, so the
    # oldest reading is the last one (delay_map_forward).
    masks = [
        jnp.asarray(np.r_[np.zeros(size - j), np.ones(j)])
        for j in range(dim + 1, size)
    ]
    stage = _make_masked_fit(generate, settings)

    def settle(
        u0: jnp.ndarray, target: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run all stages in turn and combine their flags."""
        u, bad_cost, bad_jac = u0, jnp.bool_(False), jnp.bool_(False)
        for mask in masks:
            u, stage_cost, stage_jac = stage(u, target, mask)
            bad_cost = bad_cost | stage_cost
            bad_jac = bad_jac | stage_jac
        return u, bad_cost, bad_jac

    return settle


def _make_masked_fit(generate: Callable, settings: FitSettings) -> Callable:
    """Build the fit of the readings that a 0/1 mask selects.

    Its steps are those of ``_make_step``, with the mask on the residual and on
    the Jacobian. A non-finite Jacobian entry counts, masked or not.
    """
    jac = jax.jacfwd(generate)

    def cost(
        u: jnp.ndarray, target: jnp.ndarray, mask: jnp.ndarray
    ) -> jnp.ndarray:
        """Return the masked squared residual, or ``inf`` if not finite."""
        value = jnp.sum(((target - generate(u)) * mask) ** 2)
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    def fit(
        u0: jnp.ndarray, target: jnp.ndarray, mask: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run one masked fit and return the state and its two flags."""

        def body(carry, _):
            """Do one masked damped Gauss-Newton step."""
            u, old_cost, damping, bad_cost, bad_jac = carry
            a_mat = jac(u)
            finite = jnp.isfinite(a_mat)
            a_mat = jnp.where(finite, a_mat, 0.0) * mask[:, None]
            normal = a_mat.T @ a_mat
            rhs = a_mat.T @ ((target - generate(u)) * mask)
            candidate = u + _solve_damped(normal, rhs, damping)
            new_cost = cost(candidate, target, mask)
            accept = new_cost < old_cost
            return (
                jnp.where(accept, candidate, u),
                jnp.where(accept, new_cost, old_cost),
                _next_damping(damping, accept),
                bad_cost | jnp.isinf(new_cost),
                bad_jac | ~jnp.all(finite),
            ), None

        first = cost(u0, target, mask)
        damping = settings.start_damping
        carry = (u0, first, damping, jnp.isinf(first), jnp.bool_(False))
        (u, _, _, bad_cost, bad_jac), _ = jax.lax.scan(
            body, carry, None, length=settings.continuation_steps
        )
        return u, bad_cost, bad_jac

    return fit
