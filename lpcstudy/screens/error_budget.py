"""Split the forecast error of PLP between its start state and its equations.

The physics-based forecaster (PLP) fits a start state to the noisy readings,
then integrates its equations. The error has two causes: the noise of the
readings (*start error*), and wrong equations (*model error*). This module
predicts both for each state from the local geometry, and measures both in a
controlled test. It is an exploratory screen: development seeds only, and its
numbers are never study results.

Definitions
-----------
Let ``m_k`` be the first-order difference between an orbit of the believed
equations and the true orbit, from the same window-start state::

    m_(k+1) = J_k m_k + d_k,    m_0 = 0

``J_k`` is the Jacobian of one true step and ``d_k`` the difference of one
believed step and one true step. The estimator sees ``m`` in the readings and
moves the start state to hide it. With the design matrix ``A`` of the readings
and the sensitivity ``G_H`` of the observation ``H`` steps after the window::

    start size  S_H = rho |G_H A^+|
    model part  B_H = m_H - G_H A^+ m_window
    prediction  E_H = sqrt(S_H^2 + B_H^2)

``S_H`` is the start error of ``conditions`` (noise, observability, gain and
alignment). ``B_H`` is signed and has no noise in it. The noise has mean zero,
so the two add in squares. ``B_H`` needs the true equations. Thus the budget
explains errors in a controlled test. It does not detect a fault in practice.

Two more quantities show what the readings can tell:

* The *visible* part is the root mean square of ``m_window`` that is left after
  the fit, over the root mean square that noise leaves. Much below 1, the
  window cannot show that the equations are wrong.
* The *mimic share* of a wrong term is the part of its ``B_H^2`` over all
  states, in units of ``S_H^2``, that some change of the named parameters
  reproduces. Near 1, forecast errors cannot tell the term from wrong
  parameters.

Test
----
The believed equations are exact (``exact``), have each parameter wrong by 5 %
with the signs of ``Study.setup`` (``parameters``), or have a false term
``c sin(3 u)`` in the first equation (``term``). Here ``u`` is the normalized
observation, and ``c`` gives a term with a root mean square of about 5 % of
that equation. To first order a missing term is the same case with the opposite
sign. These are the cases of the long-window method.

The measured start error is that of the exact equations with noise. The
measured model error is that of the wrong equations without noise.

Rules, at one Lyapunov time (30 steps), fixed before the first run:

* ``size_rule``: ``E_H`` explains at least half of the state-to-state variation
  of the log error, with no fitted coefficient, and more than ``S_H`` alone or
  ``|B_H|`` alone.
* ``blame_rule``: a state is *clear* if one measured part is at least twice the
  other. The geometry blames the larger predicted part. For each cause with at
  least 10 clear states, at least 80 % must be blamed correctly.

The visible part and the mimic share are reported, with no rule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings
from lpc.alignment.kernels import check_device, factor_columns, make_kernels
from lpc.alignment.shares import explained_share
from lpc.randomness import make_rng
from lpc.signal.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpc.systems.catalog import SystemSpec
from lpc.systems.orbits import make_flow_step

WRONG_SHARE: float = 0.05
"""Relative size of each parameter error, and of the false term, in the test."""

SIZE_BAR: float = 0.5
"""Smallest explained share for ``size_rule``."""

CLEAR_RATIO: float = 2.0
"""Ratio of the measured parts from which a state is clear."""

CLEAR_COUNT: int = 10
"""Smallest number of clear states of a cause that ``blame_rule`` reads."""

BLAME_BAR: float = 0.8
"""Smallest share of correct blame for ``blame_rule``."""


def shift_parameters(spec: SystemSpec, changes: dict[str, float]) -> SystemSpec:
    """Return the system with relative changes of some parameters."""
    params = {
        k: v * (1.0 + changes.get(k, 0.0)) for k, v in spec.params.items()
    }
    return replace(spec, params=params)


def add_term(ctx: SystemContext, share: float = WRONG_SHARE) -> SystemSpec:
    """Return the system with the false term ``c sin(3 u)``.

    ``c`` is ``share sqrt(2)`` times the root mean square of the first equation
    over every 50th library state. The long-window method uses the same term.
    """
    spec = ctx.spec
    mean, scale = ctx.obs_mean, ctx.obs_scale

    def shape(state: jnp.ndarray) -> jnp.ndarray:
        """Return ``sin(3 u)`` of one state."""
        return jnp.sin(3.0 * (state[spec.observed_index] - mean) / scale)

    states = jnp.asarray(ctx.library_states[::50])
    slope = jax.vmap(lambda s: spec.field_fn(s, spec.params)[0])(states)
    amplitude = float(share * jnp.sqrt(2.0 * jnp.mean(slope**2)))

    def field(state: jnp.ndarray, params: dict[str, float]) -> jnp.ndarray:
        """Evaluate the vector field with the false term."""
        return spec.field_fn(state, params).at[0].add(amplitude * shape(state))

    return replace(spec, field_fn=field)


def believed_systems(
    ctx: SystemContext, signs: np.ndarray, share: float = WRONG_SHARE
) -> dict[str, SystemSpec]:
    """Return the believed equations of the three cases.

    ``signs`` has -1 or +1 for each parameter, in the order of the system.
    """
    names = list(ctx.spec.params)
    changes = {k: share * float(s) for k, s in zip(names, signs)}
    return {
        "exact": ctx.spec,
        "parameters": shift_parameters(ctx.spec, changes),
        "term": add_term(ctx, share),
    }


def make_budget(
    ctx: SystemContext, models: list[SystemSpec], last: int
) -> Callable[[jnp.ndarray], dict[str, jnp.ndarray]]:
    """Compile the first-order budget of several believed systems.

    Parameters
    ----------
    ctx : SystemContext
        The true system.
    models : list of SystemSpec
        The believed systems, ``M`` of them.
    last : int
        Largest horizon (steps).

    Returns
    -------
    Callable
        A function of the window-start states ``(n, m)``. It returns
        ``start``, the start size for unit noise ``(n, last + 1)``; ``model``,
        the signed model part ``(n, M, last + 1)``; and ``visible``, the root
        mean square that the fit leaves in the readings, over that of unit
        noise, ``(n, M)``. All are in units of ``sigma_x``.
    """
    spec, span, size = ctx.spec, ctx.history, ctx.embed_dim
    true_step = make_flow_step(spec, spec.params, ctx.interval)
    steps = [make_flow_step(m, m.params, ctx.interval) for m in models]
    jac = jax.jacfwd(true_step)
    index = spec.observed_index
    readings = span - ctx.delay * np.arange(size)
    unwhiten = jnp.asarray(ctx.unwhiten)

    def single(state: jnp.ndarray) -> dict[str, jnp.ndarray]:
        """Return the budget of one window-start state."""

        def body(carry, _):
            """Move the orbit, its tangent and the model differences."""
            s, tangent, drift = carry
            ahead = true_step(s)
            force = jnp.stack([step(s) - ahead for step in steps])
            matrix = jac(s)
            tangent = matrix @ tangent
            drift = drift @ matrix.T + force
            return (ahead, tangent, drift), (tangent[index], drift[:, index])

        first = jnp.zeros((len(steps), spec.dim))
        _, (rows, drifts) = jax.lax.scan(
            body, (state, unwhiten, first), None, length=span + last
        )
        rows = jnp.concatenate([unwhiten[index][None], rows]) / ctx.obs_scale
        drifts = (
            jnp.concatenate([first[:, index][None], drifts]) / ctx.obs_scale
        )
        design, seen = rows[readings], drifts[readings]
        solve = jax.vmap(lambda y: factor_columns(design, y)[1], 1, 1)
        hidden = solve(seen)
        root, _ = factor_columns(design, seen[:, 0])
        left = seen - design @ hidden
        return {
            "start": jnp.linalg.norm(rows[span:] @ root, axis=1),
            "model": (drifts[span:] - rows[span:] @ hidden).T,
            "visible": jnp.sqrt(jnp.sum(left**2, axis=0) / (size - spec.dim)),
        }

    return jax.jit(jax.vmap(single))


def mimic_share(target: np.ndarray, basis: np.ndarray) -> float:
    """Return the part of ``target`` that the columns of ``basis`` reproduce.

    Parameters
    ----------
    target : np.ndarray
        Model part of the wrong term in units of the start size, ``(n,)``.
    basis : np.ndarray
        The same for each parameter, ``(n, p)``.

    Returns
    -------
    float
        One minus the squared residual of the least-squares fit, over the
        squared target. There is no constant in the fit.
    """
    residual = target - basis @ np.linalg.lstsq(basis, target)[0]
    return float(1.0 - np.sum(residual**2) / np.sum(target**2))


def size_rule(shares: dict[str, float]) -> bool:
    """Apply the fixed size rule to the explained shares of one cell."""
    return bool(
        shares["both"] >= SIZE_BAR
        and shares["both"] > max(shares["start"], shares["model"])
    )


def read_blame(
    measured: tuple[np.ndarray, np.ndarray],
    predicted: tuple[np.ndarray, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compare the blame of the geometry with the measured cause.

    Parameters
    ----------
    measured, predicted : tuple of np.ndarray
        The start part and the model part of each state, all positive.

    Returns
    -------
    dict
        For ``start`` and ``model``: the number of clear states of that cause
        and the share that the geometry blames correctly (NaN if none).
    """
    start, model = measured
    blames_model = predicted[1] > predicted[0]
    out = {}
    for name, clear, right in (
        ("start", start >= CLEAR_RATIO * model, ~blames_model),
        ("model", model >= CLEAR_RATIO * start, blames_model),
    ):
        count = int(clear.sum())
        share = float(right[clear].mean()) if count else float("nan")
        out[name] = {"clear": count, "right": share}
    return out


def blame_rule(blame: dict[str, dict[str, float]]) -> bool | None:
    """Apply the fixed blame rule, or return None if no cause is read."""
    read = [b["right"] for b in blame.values() if b["clear"] >= CLEAR_COUNT]
    return all(share >= BLAME_BAR for share in read) if read else None


def screen_budget(
    ctx: SystemContext,
    seed: int,
    settings: ScreenSettings,
    split: str = "test",
    share: float = WRONG_SHARE,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Test the error budget on one system and seed.

    Parameters
    ----------
    ctx : SystemContext
        The true system, with a library of at least ``settings.library``.
    seed : int
        Master seed of the noise and of the parameter signs.
    settings : ScreenSettings
        Size and precision. The precision must be ``double``: without noise,
        the model error can be close to the float32 rounding error.
    split : str
        The split of ``ctx`` that gives the evaluated states.
    share : float
        Relative size of the errors of the equations. The rules were fixed for
        ``WRONG_SHARE``. Another size is a follow-up.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores, with the count of dropped states, and the arrays for each
        state from which they come.

    Raises
    ------
    ValueError
        If the precision is not ``double``.
    """
    if settings.precision != "double":
        raise ValueError("the error budget needs double precision")
    check_device()
    last, noise = settings.horizons[-1], settings.noise
    lead = list(settings.horizons)
    times = ctx.split_indices[split]
    truth = ctx.eval_clean[times[:, None] + np.arange(last + 1)]
    old = ctx.eval_states[times - ctx.history]
    library = ctx.library_admissible(settings.library, last)
    noisy = ctx.library_clean + noise * ctx.library_unit_noise
    keys = delay_vectors(noisy, library, ctx.delay, ctx.embed_dim)
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)
    draw = make_rng(seed, ctx.spec.name, "screen-noise").standard_normal(
        (settings.draws, *clean.shape)
    )
    # The last set of queries has no noise. It measures the model error.
    queries = np.concatenate([clean + noise * draw, clean[None]])
    flat = jnp.asarray(queries.reshape(-1, ctx.embed_dim))

    # The label and the draw are those of Study.setup, so the signs are equal.
    signs = make_rng(seed, ctx.spec.name, "misspec").choice(
        [-1.0, 1.0], size=len(ctx.spec.params)
    )
    believed = believed_systems(ctx, signs, share)
    single = [
        shift_parameters(ctx.spec, {name: share}) for name in ctx.spec.params
    ]
    budget = make_budget(ctx, [*believed.values(), *single], last)
    parts = {k: np.asarray(v) for k, v in budget(jnp.asarray(old)).items()}
    arrays = {"start": noise * parts["start"][:, lead]}
    for k, case in enumerate(believed):
        arrays[f"model_{case}"] = np.abs(parts["model"][:, k][:, lead])
        arrays[f"visible_{case}"] = parts["visible"][:, k] / noise

    unmoved = {}
    for case, spec in believed.items():
        kernels = make_kernels(replace(ctx, spec=spec), settings)
        found = np.asarray(kernels.nearest(flat, jnp.asarray(keys)))
        starts = ctx.library_states[library[found] - ctx.history]
        fitted, accepted = kernels.fit(flat, jnp.asarray(starts))
        path = np.asarray(kernels.paths(fitted)).reshape(
            settings.draws + 1, len(times), last + 1
        )
        error = (path - truth)[:, :, lead]
        arrays[f"error_{case}"] = np.sqrt(np.mean(error[:-1] ** 2, axis=0))
        arrays[f"bias_{case}"] = np.abs(error[-1])
        unmoved[case] = int(np.sum(np.asarray(accepted) == 0))

    scores = {
        "system": ctx.spec.name,
        "wrong_share": share,
        "states": len(times),
        "fits": len(flat),
        "fits_without_step": unmoved,
        "horizons": {},
    }
    ratio = parts["model"][:, :, lead] / arrays["start"][:, None]
    for j, horizon in enumerate(lead):
        cell = {
            case: _score(arrays, case, j) for case in ("parameters", "term")
        }
        cell["exact"] = _score_exact(arrays, j)
        usable = np.isfinite(ratio[:, :, j]).all(axis=1)
        table = ratio[usable, :, j]
        cell["term"]["mimic_share"] = mimic_share(
            table[:, 2], table[:, len(believed) :]
        )
        scores["horizons"][str(horizon)] = cell
    return scores, arrays


def _score_exact(arrays: dict[str, np.ndarray], j: int) -> dict:
    """Score the start size alone, for the exact equations."""
    start, error = arrays["start"][:, j], arrays["error_exact"][:, j]
    keep = np.isfinite(start) & np.isfinite(error) & (start > 0) & (error > 0)
    share = explained_share(np.log(start[keep]), np.log(error[keep]))
    return {"dropped": int(np.sum(~keep)), "shares": {"start": share}}


def _score(arrays: dict[str, np.ndarray], case: str, j: int) -> dict:
    """Score one wrong case at horizon number ``j``."""
    start, model = arrays["start"][:, j], arrays[f"model_{case}"][:, j]
    noise_only = arrays["error_exact"][:, j]
    error, bias = arrays[f"error_{case}"][:, j], arrays[f"bias_{case}"][:, j]
    table = np.column_stack([start, model, error, bias, noise_only])
    keep = (np.isfinite(table) & (table > 0)).all(axis=1)
    start, model, error, bias, noise_only = table[keep].T
    target = np.log(error)
    shares = {
        "start": explained_share(np.log(start), target),
        "model": explained_share(np.log(model), target),
        "both": explained_share(np.log(np.hypot(start, model)), target),
    }
    blame = read_blame((noise_only, bias), (start, model))
    visible = arrays[f"visible_{case}"][keep]
    return {
        "dropped": int(np.sum(~keep)),
        "shares": shares,
        "median_ratio": float(np.median(np.hypot(start, model) / error)),
        "blame": blame,
        "visible_median": float(np.median(visible)),
        "size_passed": size_rule(shares),
        "blame_passed": blame_rule(blame),
    }
