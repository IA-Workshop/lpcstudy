"""Screen how much of the forecast error the conditions explain."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from lpc.alignment.arithmetic import ScreenSettings, real_type, to_host
from lpc.alignment.kernels import (
    check_device,
    curvature_ratio,
    make_kernels,
    rms,
)
from lpc.alignment.shares import explained_share, shapley_shares
from lpc.conditions.instability import growth_exponent
from lpc.randomness import make_rng
from lpc.signal.context import SystemContext
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.screens.rules import alignment_rule, curvature_rule, gain_rule


def screen_system(
    ctx: SystemContext, seed: int, settings: ScreenSettings, split: str = "test"
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run one screen and score the conditions.

    Parameters
    ----------
    ctx : SystemContext
        The system, with a library of at least ``settings.library`` states.
    seed : int
        Master seed of the reading noise.
    settings : ScreenSettings
        Size and precision of the screen.
    split : str
        The split of ``ctx`` that gives the evaluated states.

    Returns
    -------
    tuple[dict, dict[str, np.ndarray]]
        The scores, and the arrays for each state from which they come. The
        scores count the states that were dropped because a value was not
        finite or not positive.
    """
    check_device()
    real = real_type(settings.precision)
    kernels = make_kernels(ctx, settings)
    last, noise = settings.horizons[-1], settings.noise
    times = ctx.split_indices[split]
    truth = ctx.eval_clean[times[:, None] + np.arange(last + 1)]
    old = ctx.eval_states[times - ctx.history]
    library = ctx.library_admissible(settings.library, last)
    noisy = ctx.library_clean + noise * ctx.library_unit_noise
    keys = delay_vectors(noisy, library, ctx.delay, ctx.embed_dim)
    clean = delay_vectors(ctx.eval_clean, times, ctx.delay, ctx.embed_dim)

    # ``lift`` splits a float64 state into a pair. That transfer is the only
    # float64 value on the device in the paired mode.
    precise = jnp.float32 if settings.precision == "single" else jnp.float64
    rows = to_host(kernels.geometry(jnp.asarray(old, precise)))
    gain = np.linalg.norm(rows["rows"], axis=2)

    draw = make_rng(seed, ctx.spec.name, "screen-noise").standard_normal(
        (settings.draws, *clean.shape)
    )
    queries = (clean + noise * draw).reshape(-1, ctx.embed_dim)
    found = np.asarray(
        kernels.nearest(jnp.asarray(queries, real), jnp.asarray(keys, real))
    )
    starts = ctx.library_states[library[found] - ctx.history]
    fitted, accepted = kernels.fit(
        jnp.asarray(queries, real), jnp.asarray(starts, real)
    )
    shape = (settings.draws, len(times), -1)
    physics = np.asarray(kernels.paths(fitted), np.float64).reshape(shape)
    analog_time = library[found[:, 0]]
    analog = noisy[analog_time[:, None] + np.arange(last + 1)].reshape(shape)
    offset = (
        ctx.whiten_states(ctx.library_states[analog_time]).reshape(shape)
        - ctx.whiten_states(ctx.eval_states[times])[None]
    )
    # The same geometry at the estimate of the first draw. It uses no truth.
    guess = to_host(kernels.geometry(fitted[: len(times)]))

    lead = list(settings.horizons)
    arrays = {
        "physics_error": rms(physics - truth)[:, lead],
        "analog_error": rms(analog - truth)[:, lead],
        "observability": rows["observability"],
        "gain": gain[:, lead],
        "growth": growth_exponent(gain[:, 1:], min(settings.window, last)),
        "physics_directional": noise * rows["directional"][:, lead],
        "physics_directional_guess": noise * guess["directional"][:, lead],
        "mismatch": np.sqrt(np.mean(np.sum(offset**2, axis=2), axis=0)),
        "analog_directional": rms(
            np.einsum("nhi,kni->knh", rows["rows"], offset)
        )[:, lead],
        "curvature": curvature_ratio(ctx, kernels, old, rows, noise, precise)[
            :, lead
        ],
    }
    scores = {
        "system": ctx.spec.name,
        "precision": settings.precision,
        "states": len(times),
        # A fit that never moved is a sign of a failure, not of a good start.
        "fits": int(len(queries)),
        "fits_without_step": int(np.sum(np.asarray(accepted) == 0)),
        "horizons": {
            str(h): _score(arrays, j, h, noise) for j, h in enumerate(lead)
        },
    }
    return scores, arrays


def _score(
    arrays: dict[str, np.ndarray], j: int, horizon: int, noise: float
) -> dict:
    """Score both forecasters at horizon number ``j``, ``horizon`` steps."""
    gain = arrays["gain"][:, j]
    physics_size = noise * arrays["observability"] * gain
    analog_size = arrays["mismatch"] * gain
    implied = np.exp(arrays["growth"] * horizon)
    parts = {
        "physics_error": arrays["physics_error"][:, j],
        "analog_error": arrays["analog_error"][:, j],
        "observability": arrays["observability"],
        "gain": gain,
        "physics_size": physics_size,
        "physics_directional": arrays["physics_directional"][:, j],
        "guess": arrays["physics_directional_guess"][:, j],
        # The copied analog value carries the noise of its own reading.
        "analog_size": np.hypot(analog_size, noise),
        "analog_directional": np.hypot(
            arrays["analog_directional"][:, j], noise
        ),
        "alignment": arrays["physics_directional"][:, j] / physics_size,
        "curvature": arrays["curvature"][:, j],
        "physics_rate": noise * arrays["observability"] * implied,
        "analog_rate": np.hypot(arrays["mismatch"] * implied, noise),
    }
    parts["physics_curved"] = parts["physics_directional"] * np.sqrt(
        1.0 + parts["curvature"] ** 2
    )
    table = np.column_stack(list(parts.values()))
    keep = (np.isfinite(table) & (table > 0)).all(axis=1)
    logs = {k: np.log(v[keep]) for k, v in parts.items()}
    physics, analog = logs["physics_error"], logs["analog_error"]
    cell = {
        "dropped": int(np.sum(~keep)),
        "alignment_quantiles": [
            float(q)
            for q in np.quantile(np.exp(logs["alignment"]), [0.1, 0.5, 0.9])
        ],
        "curvature_median": float(np.median(np.exp(logs["curvature"]))),
        "physics": {
            "without": explained_share(logs["physics_size"], physics),
            "with_alignment": explained_share(
                logs["physics_directional"], physics
            ),
            "with_rate": explained_share(logs["physics_rate"], physics),
            "with_curvature": explained_share(logs["physics_curved"], physics),
            "with_alignment_at_estimate": explained_share(
                logs["guess"], physics
            ),
            "shares": shapley_shares(
                {
                    k: logs[k]
                    for k in ("observability", "gain", "alignment", "curvature")
                },
                physics,
            ),
        },
        "analog": {
            "without": explained_share(logs["analog_size"], analog),
            "with_alignment": explained_share(
                logs["analog_directional"], analog
            ),
            "with_rate": explained_share(logs["analog_rate"], analog),
        },
    }
    cell["alignment_useful"] = alignment_rule(cell)
    cell["gain_useful"] = gain_rule(cell)
    cell["curvature_useful"] = curvature_rule(cell)
    return cell
