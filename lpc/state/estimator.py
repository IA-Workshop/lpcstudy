"""Estimate the PLP state ``psi``: a learned guess plus a model-based fit.

*PLP* is the physics-based forecaster (latent-state propagation). It sees only a
noisy *delay vector* ``X_t``: a few past observations stacked together. The
estimator maps it to an estimate of the *latent* (hidden) state in two stages:

1. A small neural network (``network``) predicts the whitened state at the start
   of the delay window. It puts the fit in the correct basin of attraction.
2. A least-squares fit of the model (``window_fit``) improves that state. Then
   the model integrates it over the window, to the present state ``s_hat_t``.

Stage 2 is the maximum-likelihood estimate under Gaussian observation noise. To
first order in the noise level ``rho``, it attains the Cramer-Rao floor
``rho^2 nu^2``: the smallest error that an unbiased estimator can reach (check
V2, v3 section 6). The deployable observability proxy is ``nu`` at the estimate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from lpc.conditions.observability import make_observability
from lpc.signal.context import SystemContext
from lpc.state.fit_quality import LMDiagnostics
from lpc.state.network import TrainedNetwork
from lpc.state.window_fit import (
    FitDiagnostics,
    Refinement,
    make_continuation,
    make_generator,
    make_refinement,
)
from lpc.systems.starts import SINGLE_START, check_starts

START_DECREASE: float = 1e-6
"""Relative cost decrease that makes a switch of start *material*.

The fit keeps a start other than the network start if its final cost is
strictly lower. Round-off between two fits of the same minimum often
causes this. Only a decrease of more than this fraction of the network
cost counts as a change of basin (``lm_start_switched_material``, V7
diagnosis note, section 6, item 4). The value is dimensionless.
"""


@dataclass
class StateEstimator:
    """Hold the two-stage estimator ``psi`` and its compiled function.

    With several ``starts``, the fit runs from each start and keeps the
    estimate with the strictly lowest final cost. A tie goes to the earlier
    start, which is the network. Only the systems that name more starts in
    ``SystemSpec.estimator_starts`` use this (V7 diagnosis,
    docs/agent/notes/2026-10-25-v7-diagnosis.md, section 5). The choice is made
    before tracing, so a single-start system compiles the unchanged function.
    """

    ctx: SystemContext
    """The system: embedding, normalization and whitening."""

    network: TrainedNetwork
    """Network that predicts the whitened window-start state."""

    model_step: Callable
    """Flow map of the model for the fit and for ``nu``."""

    refine_steps: int = 6
    """Number of LM iterations. 0 turns the fit off."""

    starts: tuple[str, ...] = SINGLE_START
    """Starts of the fit, from ``starts.ESTIMATOR_STARTS``.

    * ``network``: the network estimate.
    * ``pair``: the nearest training pair (:meth:`pair_index`).
    * ``continuation``: the network estimate after ``make_continuation``."""

    _fn: Callable | None = field(default=None, repr=False)
    """The compiled function, made at the first call."""

    start_counts: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    """Tally of the start selections over all calls (:meth:`start_record`).

    It is not an init argument, so ``dataclasses.replace`` starts a new one."""

    _tree: cKDTree | None = field(default=None, init=False, repr=False)
    """Search tree of the training inputs, made at the first search."""

    def __post_init__(self) -> None:
        """Make sure that ``starts`` and ``refine_steps`` are valid.

        Raises
        ------
        ValueError
            If ``starts.check_starts`` refuses ``starts``, or if ``starts``
            names several starts with ``refine_steps < 1``. A selection by
            final cost needs a fit.
        """
        check_starts(self.starts)
        if self.starts != SINGLE_START and self.refine_steps < 1:
            raise ValueError(
                f"several starts {self.starts} need refine_steps >= 1, got "
                f"{self.refine_steps}"
            )

    @property
    def width(self) -> int:
        """Return the hidden width of the MLP (number of units)."""
        return self.network.width

    def refinement(self) -> Refinement:
        """Build the fit of this estimator for one estimate, not batched."""
        generate = make_generator(self.ctx, self.model_step)
        return make_refinement(generate, self.refine_steps)

    def continuation(self) -> Callable:
        """Build the ``continuation`` start for one estimate."""
        generate = make_generator(self.ctx, self.model_step)
        return make_continuation(generate, self.ctx)

    def pair_index(self, inputs: np.ndarray) -> np.ndarray:
        """Return the nearest estimator training pair of each input, (n,).

        ``inputs`` are noisy normalized delay vectors, ``(n, D)``. The search
        is exact and draws no random number. The ``pair`` start of row ``i``
        is ``ctx.estimator_targets[index[i]]``, a whitened window-start state
        on the attractor. It uses only the training data of PLP, never the
        analog library.

        Raises
        ------
        ValueError
            If ``inputs`` is not ``(n, D)`` or has a non-finite entry.
        """
        inputs = np.asarray(inputs, dtype=np.float64)
        if inputs.ndim != 2 or inputs.shape[1] != self.ctx.embed_dim:
            raise ValueError(
                f"inputs must be (n, {self.ctx.embed_dim}), got {inputs.shape}"
            )
        if not np.isfinite(inputs).all():
            raise ValueError("an input of the pair search is not finite")
        if self._tree is None:
            self._tree = cKDTree(
                np.asarray(self.ctx.estimator_inputs, dtype=np.float64)
            )
        _, index = self._tree.query(inputs, k=1)
        return np.asarray(index, dtype=np.int64)

    def start_record(self) -> dict:
        """Return the tally of the start selections, for several starts only.

        * ``starts``: the names of the starts.
        * ``estimates``: the number of estimates.
        * ``selected``: for each start name, the estimates that kept it.
        * ``lm_start_switched``: the estimates that kept a start other than
          the network start.
        * ``lm_start_switched_material``: of those, the estimates whose cost
          was lower by more than ``START_DECREASE`` relative.

        Each count is 0 before the first call.
        """
        counts = self.start_counts
        material = "lm_start_switched_material"
        return {
            "starts": list(self.starts),
            "estimates": counts.get("estimates", 0),
            "selected": {
                name: counts.get(f"selected/{name}", 0) for name in self.starts
            },
            "lm_start_switched": counts.get("lm_start_switched", 0),
            material: counts.get(material, 0),
        }

    def _tally(self, lm: LMDiagnostics) -> None:
        """Add the start selections of one call to ``start_counts``."""
        picked = np.asarray(lm.start_selected).ravel()
        new = {
            "estimates": picked.size,
            **{
                f"selected/{name}": np.sum(picked == i)
                for i, name in enumerate(self.starts)
            },
            "lm_start_switched": np.sum(picked != 0),
            "lm_start_switched_material": np.sum(lm.start_material),
        }
        for key, count in new.items():
            self.start_counts[key] = self.start_counts.get(key, 0) + int(count)

    def _build(self) -> Callable:
        """Compile the batched estimator.

        The result is ``run(inputs) -> (states, nu, LMDiagnostics)``.
        """
        ctx = self.ctx
        single = self.starts == SINGLE_START
        batched = jax.jit(
            jax.vmap(_fit_one_start(self) if single else _fit_all_starts(self))
        )
        nu_fn = make_observability(
            self.model_step,
            ctx.spec.observed_index,
            ctx.obs_scale,
            ctx.whiten,
            ctx.delay,
            ctx.embed_dim,
        )

        def run(
            inputs: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, LMDiagnostics]:
            """Estimate the states, ``nu`` and the diagnostics of a batch."""
            x = jnp.asarray(inputs)
            guess = jnp.asarray(self.network.predict(x))
            starts = (guess,) if single else (guess, self._pair(inputs, guess))
            state, oldest, *diagnostics = batched(x, *starts)
            nu = nu_fn(oldest)
            fields = jax.tree.leaves(diagnostics)
            return (
                np.asarray(state),
                np.asarray(nu),
                LMDiagnostics(*(np.asarray(values) for values in fields)),
            )

        return run

    def _pair(self, inputs: np.ndarray, guess: jnp.ndarray) -> jnp.ndarray:
        """Return the ``pair`` starts, or ``guess`` if no start needs them."""
        if "pair" not in self.starts:
            return guess
        return jnp.asarray(self.ctx.estimator_targets[self.pair_index(inputs)])

    def estimate_counted(
        self, inputs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LMDiagnostics]:
        """Estimate the states and ``nu``, and flag each replacement.

        ``inputs`` are noisy normalized delay vectors, ``(n, D)``. A
        non-finite coordinate becomes its invariant mean, and a non-finite
        ``nu`` becomes ``1e6``.

        Returns
        -------
        states, nu : np.ndarray
            Physical state estimates ``s_hat_t``, ``(n, m)``, and
            ``nu(s_hat)``, ``(n,)``, after the replacements.
        state_replaced, nu_replaced : np.ndarray
            Boolean, ``(n,)``. ``invariant_mean_replacements`` counts the
            estimates with a replaced coordinate, not the coordinates.
            ``nu_replacements`` counts the second array.
        lm : LMDiagnostics
            The diagnostics of each fit. With several starts, the call also
            adds the selections to ``start_counts``.
        """
        if self._fn is None:
            self._fn = self._build()
        states, nu, lm = self._fn(inputs)
        if lm.start_selected is not None:
            self._tally(lm)
        finite_nu = np.isfinite(nu)
        finite_state = np.isfinite(states)
        nu = np.where(finite_nu, nu, 1e6)
        states = np.where(finite_state, states, self.ctx.state_mean)
        return states, nu, ~finite_state.all(axis=1), ~finite_nu, lm

    def estimate(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the first two results of :meth:`estimate_counted`."""
        states, nu, *_ = self.estimate_counted(inputs)
        return states, nu


def _make_finisher(estimator: StateEstimator) -> Callable:
    """Build the step from a fitted start to the state at the window end.

    The function returns that state and the physical window-start state.
    """
    ctx, step = estimator.ctx, estimator.model_step
    root = jnp.asarray(ctx.unwhiten)
    mean = jnp.asarray(ctx.state_mean)

    def finish(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Integrate one whitened window-start state over the window."""
        oldest = mean + root @ u
        newest = jax.lax.fori_loop(0, ctx.history, lambda _, s: step(s), oldest)
        return newest, oldest

    return finish


def _fit_one_start(estimator: StateEstimator) -> Callable:
    """Build the estimate of one input from the network start.

    If the fit is off, the residual is the cost at the start. It is defined,
    but nothing uses it.
    """
    parts = estimator.refinement()
    finish = _make_finisher(estimator)

    def fit(x: jnp.ndarray, guess: jnp.ndarray) -> tuple:
        """Return the state, the window start and the diagnostics."""
        u, diagnostics = parts.refine(guess, x)
        return *finish(u), diagnostics

    return fit


def _fit_all_starts(estimator: StateEstimator) -> Callable:
    """Build the estimate of one input from several starts.

    The non-finite flags are the union over all starts and stages. The other
    diagnostics are those of the selected start.
    """
    names = estimator.starts
    refine = estimator.refinement().refine
    settle = estimator.continuation() if "continuation" in names else None
    finish = _make_finisher(estimator)

    def fit_from(
        name: str, x: jnp.ndarray, points: dict[str, jnp.ndarray]
    ) -> tuple[jnp.ndarray, FitDiagnostics]:
        """Fit one input from the named start."""
        if name != "continuation":
            return refine(points[name], x)
        u, bad_cost, bad_jac = settle(points["network"], x)
        u, diag = refine(u, x)
        return u, diag._replace(
            nonfinite_cost=diag.nonfinite_cost | bad_cost,
            nonfinite_jacobian=diag.nonfinite_jacobian | bad_jac,
        )

    def fit(x: jnp.ndarray, guess: jnp.ndarray, pair: jnp.ndarray) -> tuple:
        """Return the state, its window start, the diagnostics and the choice."""
        points = {"network": guess, "pair": pair}
        fits = [fit_from(name, x, points) for name in names]
        finals = jnp.stack([u for u, _ in fits])
        diags = FitDiagnostics(*map(jnp.stack, zip(*(d for _, d in fits))))
        pick, material = _pick_start(diags.residual)
        chosen = FitDiagnostics(
            residual=diags.residual[pick],
            accepted=diags.accepted[pick],
            nonfinite_cost=jnp.any(diags.nonfinite_cost),
            nonfinite_jacobian=jnp.any(diags.nonfinite_jacobian),
            late_progress=diags.late_progress[pick],
        )
        return *finish(finals[pick]), chosen, pick, material

    return fit


def _pick_start(costs: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the start of the lowest cost, and if the switch is material.

    ``jnp.argmin`` gives a tie to the first start, the network.
    """
    pick = jnp.argmin(costs)
    network = costs[0]
    material = (pick > 0) & (
        (network - costs[pick] > START_DECREASE * network) | jnp.isinf(network)
    )
    return pick, material
