"""Estimate the PLP state ``psi``: a learned guess plus a model-based fit.

The study design is docs/study/proposal_and_methods_v3.md (v3). *PLP* is
the physics-based forecaster (latent-state propagation). It estimates the
hidden state, then integrates the known equations. PLP sees only a noisy
*delay vector*: a few past observations stacked together. The estimator
``psi`` maps a noisy delay vector ``X_t`` to an estimate of the *latent*
(hidden) state in two stages:

1. A multilayer perceptron (MLP), a small neural network from
   ``network``, predicts the whitened state at the start of the delay
   window, ``u0 ~ s_bar_{t-(D-1) tau}``. It is trained on a separate
   trajectory, with fresh noise for each minibatch.
2. Levenberg-Marquardt (LM) iterations minimize ``||X_t - G'(u)||^2``. LM
   is a damped form of Gauss-Newton least squares. ``G'(u)`` is the
   noise-free delay vector that the known model gives when it integrates
   forward from ``u``. This *forward parametrization* needs no backward
   integration. The fitted window-start state is then integrated over the
   window to give ``s_hat_t``.

Stage 2 is the maximum-likelihood estimate under Gaussian observation
noise. To first order in the noise level ``rho``, it attains the
Cramer-Rao floor ``rho^2 nu^2``: the smallest error that an unbiased
estimator can reach (check V2, v3 section 6). Stage 1 only puts the start
in the correct basin of attraction. The deployable observability proxy is
``nu`` at the fitted estimate.

Stage 2 runs from the network start only, unless the
``SystemSpec.estimator_starts`` of a system names more starts. Then the
fit runs from each start and keeps the estimate with the strictly lowest
final cost. A tie goes to the network start. The extra starts are the
nearest training pair and the window continuation. See the diagnosis of
the efficiency check V7 in docs/agent/notes/2026-10-25-v7-diagnosis.md,
section 5. Python makes the choice before tracing, so a single-start
system compiles the unchanged function.

``lpc.conditions.observability`` supplies the delay map and ``nu``.
``lpc.forecast.draws`` calls ``StateEstimator`` to build the PLP forecasts.
``lm_summary`` condenses the LM diagnostics for the reports.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from lpc.conditions.observability import delay_map_forward, make_observability
from lpc.signal.context import SystemContext
from lpc.state.fit_quality import LATE_DECREASE, LATE_WINDOW, LMDiagnostics
from lpc.state.network import TrainedNetwork
from lpc.systems.starts import SINGLE_START, check_starts

CONTINUATION_STEPS: int = 5
"""Number of LM iterations in each stage of the ``continuation`` start.

The V7 diagnosis tested this value
(docs/agent/notes/2026-10-25-v7-diagnosis.md, section 3).
"""

START_DECREASE: float = 1e-6
"""Relative cost decrease that makes a switch of start *material*.

The fit keeps a start other than the network start if its final cost is
strictly lower. Round-off between two fits of the same minimum often
causes this. Only a decrease of more than this fraction of the network
cost counts as a change of basin (``lm_start_switched_material``, V7
diagnosis note, section 6, item 4). The value is dimensionless.
"""


class Refinement(NamedTuple):
    """Hold the parts of the compiled LM loop of one estimator.

    ``StateEstimator.refinement`` describes the four functions.
    """

    refine: Callable
    trace: Callable
    cost: Callable
    generate: Callable


@dataclass
class StateEstimator:
    """Hold the two-stage estimator ``psi`` and its compiled function.

    Attributes
    ----------
    ctx : SystemContext
        System context (embedding, normalization, whitening).
    network : TrainedNetwork
        MLP that predicts the whitened window-start state.
    model_step : Callable
        Flow map of the model for the fit and for ``nu``.
    refine_steps : int
        Number of LM iterations. 0 turns the fit off.
    starts : tuple[str, ...]
        Starts of the fit, from ``starts.ESTIMATOR_STARTS``. The default
        ``("network",)`` builds the unchanged single-start function of the
        frozen pipeline. With more starts, the fit runs ``refine_steps``
        iterations from each start. It keeps the strictly lowest final
        cost, and a tie goes to the earlier start, which is the network.
        See :meth:`pair_index` and :meth:`continuation`. Several starts
        need ``refine_steps >= 1``.
    start_counts : dict[str, int]
        Running tally of the start selections over all calls of
        :meth:`estimate_counted`, for several starts only (see
        :meth:`start_record`). It is not an init argument, so
        ``dataclasses.replace`` starts a new tally.

    Notes
    -----
    Handling of bad values. Inside the fit, two items are part of the
    algorithm, not data handling: the ``1e-12`` added to the damping scale
    and the accept-or-reject step. A non-finite candidate cost (mapped to
    ``inf``, so the step is rejected) and a non-finite Jacobian entry (set
    to 0) are also internal to the algorithm. The scan carry counts them
    for each estimate (``LMDiagnostics.nonfinite_cost`` and
    ``nonfinite_jacobian``). After the compiled function,
    :meth:`estimate_counted` replaces and counts a non-finite ``nu`` and a
    non-finite state coordinate.

    Diagnostics. The fit stops after a fixed ``refine_steps`` iterations,
    with no tolerance stop. Each estimate also reports the achieved
    residual, the number of accepted iterations (round-off accepts after
    convergence included) and ``late_progress``. None of them changes a
    value or a decision. The arithmetic of the loop does not change,
    because the carry gains only integer and boolean fields.
    """

    ctx: SystemContext
    network: TrainedNetwork
    model_step: Callable
    refine_steps: int = 6
    starts: tuple[str, ...] = SINGLE_START
    _fn: Callable | None = field(default=None, repr=False)
    start_counts: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _tree: cKDTree | None = field(default=None, init=False, repr=False)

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
        """Build the LM loop of this estimator for one estimate, not vmapped.

        The production loop and the test trace share one step closure, so
        they run the same arithmetic.

        * ``refine(u0, target)`` returns ``(u_final, diag)``. ``diag`` is
          the tuple ``(residual, accepted, nonfinite_cost,
          nonfinite_jacobian, late_progress)``.
        * ``trace(u0, target)`` returns ``(u_final, diag, (u_k, c_k,
          accept_k))``: the iterate, the carried cost and the accept flag of
          each iteration. Only tests call it, never the pipeline.

        Returns
        -------
        Refinement
            ``refine``, ``trace``, ``cost`` and ``generate``.
        """
        ctx = self.ctx
        root = jnp.asarray(ctx.unwhiten)
        mean = jnp.asarray(ctx.state_mean)
        fwd = delay_map_forward(
            self.model_step,
            ctx.spec.observed_index,
            ctx.obs_mean,
            ctx.obs_scale,
            ctx.delay,
            ctx.embed_dim,
        )
        n_iter = self.refine_steps
        first_late = max(0, n_iter - LATE_WINDOW)

        def generate(u: jnp.ndarray) -> jnp.ndarray:
            """Return the noise-free delay vector ``G'(u)`` (sigma_x units)."""
            return fwd(mean + root @ u)

        jac = jax.jacfwd(generate)

        def cost(u: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
            """Return ``||target - G'(u)||^2``, or ``inf`` if not finite."""
            resid = target - generate(u)
            value = jnp.sum(resid**2)
            return jnp.where(jnp.isfinite(value), value, jnp.inf)

        def lm_step(carry, target):
            """Do one damped Gauss-Newton step and update the counters."""
            # The float expressions are those of the original loop, in the
            # same order. The carry gains only integer and boolean fields.
            # Test L4 of tests/unit/test_estimation.py and check V1 test
            # this.
            u, c_u, damping, n_acc, bad_cost, bad_jac, late, k = carry
            dim = u.shape[0]
            a_mat = jac(u)
            finite = jnp.isfinite(a_mat)
            a_mat = jnp.where(finite, a_mat, 0.0)
            normal = a_mat.T @ a_mat
            rhs = a_mat.T @ (target - generate(u))
            scale = jnp.trace(normal) / dim + 1e-12
            delta = jnp.linalg.solve(
                normal + damping * scale * jnp.eye(dim), rhs
            )
            cand = u + delta
            c_cand = cost(cand, target)
            accept = c_cand < c_u
            u_new = jnp.where(accept, cand, u)
            c_new = jnp.where(accept, c_cand, c_u)
            damping_new = jnp.where(accept, damping / 3.0, damping * 4.0)
            # An accept from an infinite carried cost (non-finite start) has
            # a finite candidate, so it is material by definition. The test
            # below needs the isinf term, because inf - c > 1e-6 inf is
            # False in floating point.
            material = (
                accept
                & ((c_u - c_cand > LATE_DECREASE * c_u) | jnp.isinf(c_u))
                & (k >= first_late)
            )
            new = (
                u_new,
                c_new,
                damping_new,
                n_acc + accept.astype(jnp.int32),
                bad_cost | jnp.isinf(c_cand),
                bad_jac | ~jnp.all(finite),
                jnp.where(material, jnp.int32(1), late),
                k + 1,
            )
            return new, (u_new, c_new, accept)

        def start(u0: jnp.ndarray, target: jnp.ndarray):
            """Return the initial carry of the loop, with damping 1e-3."""
            c0 = cost(u0, target)
            return (
                u0,
                c0,
                1e-3,
                jnp.int32(0),
                jnp.isinf(c0),
                jnp.bool_(False),
                jnp.int32(0),
                jnp.int32(0),
            )

        def diagnostics(carry):
            """Return the diagnostic fields of the final carry."""
            _, c_final, _, n_acc, bad_cost, bad_jac, late, _ = carry
            return c_final, n_acc, bad_cost, bad_jac, late

        def refine(u0: jnp.ndarray, target: jnp.ndarray):
            """Run the loop and return the final state and diagnostics."""

            def body(carry, _):
                """Do one step and drop the per-iteration output."""
                return lm_step(carry, target)[0], None

            carry, _ = jax.lax.scan(
                body, start(u0, target), None, length=n_iter
            )
            return carry[0], diagnostics(carry)

        def trace(u0: jnp.ndarray, target: jnp.ndarray):
            """Run the loop and also return the values of each iteration."""

            def body(carry, _):
                """Do one step and keep the per-iteration output."""
                return lm_step(carry, target)

            carry, ys = jax.lax.scan(
                body, start(u0, target), None, length=n_iter
            )
            return carry[0], diagnostics(carry), ys

        return Refinement(
            refine=refine, trace=trace, cost=cost, generate=generate
        )

    def continuation(self) -> Callable:
        """Build the window-continuation start for one estimate.

        From a start ``u0``, the function runs LM on only the ``j`` oldest
        delay coordinates, for ``j = m + 1, ..., D - 1`` in turn. ``m`` is
        the number of state components. Each stage runs
        ``CONTINUATION_STEPS`` iterations, with the damping set again to
        ``1e-3``. A mask removes the newer coordinates from the residual
        and the Jacobian. The step arithmetic is that of :meth:`refinement`
        with the 0/1 mask, as ``cont`` in the V7 diagnosis note, section 3.
        If ``D <= m + 1``, there is no stage and the start is ``u0``.

        Returns
        -------
        Callable
            ``settle(u0, target) -> (u, nonfinite_cost, nonfinite_jacobian)``.
            The first flag is True if a masked cost was not finite in a
            stage (mapped to ``inf``, so the step was rejected). The second
            is True if a Jacobian entry, masked or not, was not finite in a
            stage (set to 0).
        """
        ctx = self.ctx
        root = jnp.asarray(ctx.unwhiten)
        mean = jnp.asarray(ctx.state_mean)
        fwd = delay_map_forward(
            self.model_step,
            ctx.spec.observed_index,
            ctx.obs_mean,
            ctx.obs_scale,
            ctx.delay,
            ctx.embed_dim,
        )
        big_d = ctx.embed_dim
        dim = int(root.shape[1])
        # X_t[k] observes the window start advanced by (D - 1 - k) tau, so the
        # oldest coordinate is the last one (delay_map_forward).
        masks = [
            jnp.asarray(np.r_[np.zeros(big_d - j), np.ones(j)])
            for j in range(dim + 1, big_d)
        ]

        def generate(u: jnp.ndarray) -> jnp.ndarray:
            """Return the noise-free delay vector ``G'(u)`` (sigma_x units)."""
            return fwd(mean + root @ u)

        jac = jax.jacfwd(generate)

        def cost(u, target, mask):
            """Return the masked squared residual, or ``inf`` if not finite."""
            resid = (target - generate(u)) * mask
            value = jnp.sum(resid**2)
            return jnp.where(jnp.isfinite(value), value, jnp.inf)

        def stage(u0, target, mask):
            """Run one masked stage and return the state and its two flags."""

            def body(carry, _):
                """Do one masked damped Gauss-Newton step."""
                u, c_u, damping, bad_cost, bad_jac = carry
                a_mat = jac(u)
                finite = jnp.isfinite(a_mat)
                a_mat = jnp.where(finite, a_mat, 0.0) * mask[:, None]
                normal = a_mat.T @ a_mat
                rhs = a_mat.T @ ((target - generate(u)) * mask)
                scale = jnp.trace(normal) / dim + 1e-12
                delta = jnp.linalg.solve(
                    normal + damping * scale * jnp.eye(dim), rhs
                )
                cand = u + delta
                c_cand = cost(cand, target, mask)
                accept = c_cand < c_u
                return (
                    jnp.where(accept, cand, u),
                    jnp.where(accept, c_cand, c_u),
                    jnp.where(accept, damping / 3.0, damping * 4.0),
                    bad_cost | jnp.isinf(c_cand),
                    bad_jac | ~jnp.all(finite),
                ), None

            c0 = cost(u0, target, mask)
            carry, _ = jax.lax.scan(
                body,
                (u0, c0, 1e-3, jnp.isinf(c0), jnp.bool_(False)),
                None,
                length=CONTINUATION_STEPS,
            )
            return carry[0], carry[3], carry[4]

        def settle(u0: jnp.ndarray, target: jnp.ndarray):
            """Run all stages in turn and combine their flags."""
            u, bad_cost, bad_jac = u0, jnp.bool_(False), jnp.bool_(False)
            for mask in masks:
                u, stage_cost, stage_jac = stage(u, target, mask)
                bad_cost = bad_cost | stage_cost
                bad_jac = bad_jac | stage_jac
            return u, bad_cost, bad_jac

        return settle

    def pair_index(self, inputs: np.ndarray) -> np.ndarray:
        """Return the nearest estimator training pair of each input.

        The search uses Euclidean distance over ``ctx.estimator_inputs``,
        the noise-free normalized delay vectors that trained the network. It
        uses ``scipy.spatial.cKDTree``, built one time for each estimator.
        The search is exact, deterministic and on the host, and it draws no
        random number. The ``pair`` start of row ``i`` is
        ``ctx.estimator_targets[index[i]]``, a whitened window-start state
        on the attractor. It uses only the training data of PLP, never the
        analog library.

        Parameters
        ----------
        inputs : np.ndarray
            Noisy normalized delay vectors, finite, shape ``(n, D)`` for
            ``n`` inputs and ``D`` delay coordinates (units of sigma_x).

        Returns
        -------
        np.ndarray
            Integer row indices ``(n,)``.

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

        Returns
        -------
        dict
            * ``starts``: the names of the starts.
            * ``estimates``: the number of estimates.
            * ``selected``: for each start name, the estimates that kept it.
            * ``lm_start_switched``: the estimates that kept a start other
              than the network start.
            * ``lm_start_switched_material``: of those, the estimates whose
              cost was lower by more than ``START_DECREASE`` relative (see
              ``LMDiagnostics``).

            Each count is 0 before the first call.
        """
        counts = self.start_counts
        selected = {
            name: int(counts.get(f"selected/{name}", 0)) for name in self.starts
        }
        return {
            "starts": list(self.starts),
            "estimates": int(counts.get("estimates", 0)),
            "selected": selected,
            "lm_start_switched": int(counts.get("lm_start_switched", 0)),
            "lm_start_switched_material": int(
                counts.get("lm_start_switched_material", 0)
            ),
        }

    def _tally(self, lm: LMDiagnostics) -> None:
        """Add the start selections of one call to ``start_counts``."""
        picked = np.asarray(lm.start_selected).ravel()
        material = np.asarray(lm.start_material).ravel()
        counts = self.start_counts
        counts["estimates"] = counts.get("estimates", 0) + int(picked.size)
        for i, name in enumerate(self.starts):
            key = f"selected/{name}"
            counts[key] = counts.get(key, 0) + int(np.sum(picked == i))
        counts["lm_start_switched"] = counts.get("lm_start_switched", 0) + int(
            np.sum(picked != 0)
        )
        counts["lm_start_switched_material"] = counts.get(
            "lm_start_switched_material", 0
        ) + int(np.sum(material))

    def _build_multi(self) -> Callable:
        """Compile the batched estimator with several starts.

        The unchanged loop of :meth:`refinement` (``refine_steps``
        iterations) fits each start:

        * ``network`` starts from the network estimate.
        * ``pair`` starts from the nearest training pair (:meth:`pair_index`).
        * ``continuation`` starts from the network estimate after
          :meth:`continuation`.

        The function keeps the estimate with the strictly lowest final cost
        (``jnp.argmin``, so a tie goes to the first start, the network).
        ``LMDiagnostics`` describes the diagnostics.

        Returns
        -------
        Callable
            ``run(inputs) -> (states, nu, LMDiagnostics)``.
        """
        ctx = self.ctx
        root = jnp.asarray(ctx.unwhiten)
        mean = jnp.asarray(ctx.state_mean)
        span = ctx.history
        step = self.model_step
        nu_fn = make_observability(
            step,
            ctx.spec.observed_index,
            ctx.obs_scale,
            ctx.whiten,
            ctx.delay,
            ctx.embed_dim,
        )
        names = self.starts
        parts = self.refinement()
        settle = self.continuation() if "continuation" in names else None

        def advance(s_old: jnp.ndarray) -> jnp.ndarray:
            """Integrate a window-start state to the end of the window."""
            return jax.lax.fori_loop(0, span, lambda _, s: step(s), s_old)

        def single(x: jnp.ndarray, u_net: jnp.ndarray, u_pair: jnp.ndarray):
            """Fit each start for one input and keep the lowest cost."""
            finals, diags = [], []
            for name in names:
                if name == "network":
                    u, diag = parts.refine(u_net, x)
                elif name == "pair":
                    u, diag = parts.refine(u_pair, x)
                else:
                    u_cont, stage_cost, stage_jac = settle(u_net, x)
                    u, diag = parts.refine(u_cont, x)
                    diag = (
                        diag[0],
                        diag[1],
                        diag[2] | stage_cost,
                        diag[3] | stage_jac,
                        diag[4],
                    )
                finals.append(u)
                diags.append(diag)
            costs = jnp.stack([d[0] for d in diags])
            pick = jnp.argmin(costs)
            residual = costs[pick]
            c_net = costs[0]
            material = (pick > 0) & (
                (c_net - residual > START_DECREASE * c_net) | jnp.isinf(c_net)
            )
            diag = (
                residual,
                jnp.stack([d[1] for d in diags])[pick],
                jnp.any(jnp.stack([d[2] for d in diags])),
                jnp.any(jnp.stack([d[3] for d in diags])),
                jnp.stack([d[4] for d in diags])[pick],
            )
            s_old = mean + root @ jnp.stack(finals)[pick]
            return advance(s_old), s_old, diag, pick, material

        batched = jax.jit(jax.vmap(single))

        def run(
            inputs: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, LMDiagnostics]:
            """Estimate the states, ``nu`` and the diagnostics of a batch."""
            x = jnp.asarray(inputs)
            u_net = jnp.asarray(self.network.predict(x))
            u_pair = (
                jnp.asarray(ctx.estimator_targets[self.pair_index(inputs)])
                if "pair" in names
                else u_net
            )
            s_t, s_old, diag, pick, material = batched(x, u_net, u_pair)
            nu = nu_fn(s_old)
            residual, accepted, bad_cost, bad_jac, late = (
                np.asarray(d) for d in diag
            )
            return (
                np.asarray(s_t),
                np.asarray(nu),
                LMDiagnostics(
                    residual=residual,
                    accepted=accepted,
                    nonfinite_cost=bad_cost,
                    nonfinite_jacobian=bad_jac,
                    late_progress=late,
                    start_selected=np.asarray(pick),
                    start_material=np.asarray(material),
                ),
            )

        return run

    def _build(self) -> Callable:
        """Compile the batched estimator from inputs to states and ``nu``.

        With several starts, the method returns :meth:`_build_multi`.

        Returns
        -------
        Callable
            ``run(inputs) -> (states, nu, LMDiagnostics)``.
        """
        if self.starts != SINGLE_START:
            return self._build_multi()
        ctx = self.ctx
        root = jnp.asarray(ctx.unwhiten)
        mean = jnp.asarray(ctx.state_mean)
        span = ctx.history
        step = self.model_step
        nu_fn = make_observability(
            step,
            ctx.spec.observed_index,
            ctx.obs_scale,
            ctx.whiten,
            ctx.delay,
            ctx.embed_dim,
        )
        n_iter = self.refine_steps
        parts = self.refinement()

        def advance(s_old: jnp.ndarray) -> jnp.ndarray:
            """Integrate a window-start state to the end of the window."""
            return jax.lax.fori_loop(0, span, lambda _, s: step(s), s_old)

        def single(x: jnp.ndarray, u0: jnp.ndarray):
            """Fit one input from the network start."""
            if n_iter > 0:
                u, diag = parts.refine(u0, x)
            else:
                # The fit is off. The residual is the cost at the start. It
                # is defined, but nothing uses it.
                c0 = parts.cost(u0, x)
                u, diag = u0, (
                    c0,
                    jnp.int32(0),
                    jnp.isinf(c0),
                    jnp.bool_(False),
                    jnp.int32(0),
                )
            s_old = mean + root @ u
            return advance(s_old), s_old, diag

        batched = jax.jit(jax.vmap(single))

        def run(
            inputs: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, LMDiagnostics]:
            """Estimate the states, ``nu`` and the diagnostics of a batch."""
            u0 = jnp.asarray(self.network.predict(jnp.asarray(inputs)))
            s_t, s_old, diag = batched(jnp.asarray(inputs), u0)
            nu = nu_fn(s_old)
            residual, accepted, bad_cost, bad_jac, late = (
                np.asarray(d) for d in diag
            )
            return (
                np.asarray(s_t),
                np.asarray(nu),
                LMDiagnostics(
                    residual=residual,
                    accepted=accepted,
                    nonfinite_cost=bad_cost,
                    nonfinite_jacobian=bad_jac,
                    late_progress=late,
                ),
            )

        return run

    def estimate_counted(
        self, inputs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LMDiagnostics]:
        """Estimate the states and ``nu``, and flag each replacement.

        A non-finite ``nu`` becomes ``1e6``. A non-finite coordinate becomes
        the invariant mean of that coordinate. This is a replacement, not a
        wrong-basin estimate, because no finite state came back. The host
        computes the flags after the compiled function, so the values do
        not depend on them.

        Parameters
        ----------
        inputs : np.ndarray
            Noisy normalized delay vectors, shape ``(n, D)`` for ``n``
            inputs and ``D`` delay coordinates (units of sigma_x).

        Returns
        -------
        states : np.ndarray
            Physical state estimates ``s_hat_t`` after replacement, shape
            ``(n, m)`` for ``m`` state components.
        nu : np.ndarray
            ``nu(s_hat)`` after replacement, shape ``(n,)``.
        state_replaced : np.ndarray
            Boolean ``(n,)``: True if the method replaced at least one
            non-finite coordinate of the estimate.
            ``invariant_mean_replacements`` counts these estimates, not
            coordinates.
        nu_replaced : np.ndarray
            Boolean ``(n,)``: True if ``nu`` was not finite and was replaced
            (``nu_replacements``).
        lm : LMDiagnostics
            For each estimate: the residual, the accepted iterations, the
            non-finite cost and Jacobian flags and ``late_progress`` of the
            LM fit. With several starts, it also holds the selected start,
            and the call adds the selections to ``start_counts``.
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
        """Estimate physical states and the observability factor.

        This calls :meth:`estimate_counted` and drops the flags.

        Parameters
        ----------
        inputs : np.ndarray
            Noisy normalized delay vectors ``(n, D)``.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Physical state estimates ``s_hat_t`` ``(n, m)`` and
            ``nu(s_hat)`` ``(n,)``. A non-finite ``nu`` becomes ``1e6`` and
            a non-finite coordinate becomes its invariant mean.
        """
        states, nu, *_ = self.estimate_counted(inputs)
        return states, nu
