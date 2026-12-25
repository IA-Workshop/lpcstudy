"""Build the forecast origins of one split, with matched noisy histories.

An *origin* is a start point of a forecast on the evaluation trajectory,
with ``E`` noisy histories (noise draws). The *window* of an origin is the
noisy history of ``W`` steps that ends at the origin. The windows and the
delay vectors of the existing evaluation draws hold the same noisy values
at the positions that they share. Thus:

* Column ``j`` of the existing evaluation noise is at offset ``-j tau`` of
  the window. Here ``tau`` is the delay (steps). So
  ``windows[..., length - 1 - j * tau]`` is bit for bit the input ``j`` of
  the evaluation draw.
* The other positions take noise from one stream, labeled
  ``"rq5-window-fill"``.
* The verification noise is the existing ``"verify"`` stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.data.context import SystemContext
from lpcstudy.cells.study import Study

PARTITIONS: dict[str, str] = {
    "construction": "train",
    "calibration": "validation",
    "test": "heldout",
}
"""Name of the partition of each split, as the stored records give it."""
FILL_LABEL = "rq5-window-fill"
"""Random stream label of the noise at the window positions that are not in
the delay vector."""


@dataclass(frozen=True)
class EvalOrigins:
    """Hold the origins of one split, their noisy windows and clean futures.

    Attributes
    ----------
    seed_id : str
        Development seed id.
    system : str
        System name.
    split : str
        ``"construction"``, ``"calibration"`` or ``"test"``.
    partition : str
        ``"train"``, ``"validation"`` or ``"heldout"``.
    times : np.ndarray
        Indices of the ``n`` origins in the evaluation trajectory, ``(n,)``.
    windows : np.ndarray
        Noisy normalized observations that end at each origin,
        ``(n, E, W)``: ``E`` noise draws, window length ``W`` (steps).
    future_clean : np.ndarray
        Noise-free observations at steps 1 to ``H_max``, ``(n, H_max)``.
        ``H_max`` is the largest horizon (steps).
    verify_noise : np.ndarray
        Verification noise, scaled by ``noise``, ``(n, E, H_max)``
        (fraction of ``sigma_x``).
    noise : float
        Noise level as a fraction of ``sigma_x``.
    delay : int
        Delay ``tau`` in steps.
    embed_dim : int
        Embedding dimension ``D``.
    """

    seed_id: str
    system: str
    split: str
    partition: str
    times: np.ndarray
    windows: np.ndarray
    future_clean: np.ndarray
    verify_noise: np.ndarray
    noise: float
    delay: int
    embed_dim: int


def window_length(ctx: SystemContext, length: int | None = None) -> int:
    """Return the window length ``W`` after a check of its range.

    The shortest window holds one delay vector: ``(D - 1) tau + 1`` steps,
    with ``D`` the embedding dimension and ``tau`` the delay (steps).

    Parameters
    ----------
    ctx : SystemContext
        System context.
    length : int, optional
        Requested length (steps). The default is ``(D - 1) tau + 1``.

    Returns
    -------
    int
        The length ``W`` (steps).

    Raises
    ------
    ValueError
        If ``W`` is below ``(D - 1) tau + 1`` or above ``2 (D - 1) tau + 1``.
    """
    base = ctx.history + 1
    if length is None:
        return base
    if not base <= length <= 2 * ctx.history + 1:
        raise ValueError(
            f"window length {length} outside [{base}, {2 * ctx.history + 1}]"
        )
    return int(length)


def build_origins(
    study: Study,
    ctx: SystemContext,
    split: str,
    noise: float,
    n_draws: int,
    length: int | None = None,
    seed_id: str = "",
) -> EvalOrigins:
    """Build the origins of one split.

    Parameters
    ----------
    study : Study
        Gives the master seed and the shared unit noise.
    ctx : SystemContext
        System context.
    split : str
        A key of ``PARTITIONS``.
    noise : float
        Noise level ``rho`` as a fraction of ``sigma_x``.
    n_draws : int
        Number ``E`` of noise draws for each origin.
    length : int, optional
        Window length ``W`` (steps). See ``window_length``.
    seed_id : str, optional
        Seed id to record in the result.

    Returns
    -------
    EvalOrigins
        The origins.

    Raises
    ------
    ValueError
        For an unknown split, a length out of range, or an origin with less
        history than the window needs.
    """
    if split not in PARTITIONS:
        raise ValueError(f"unknown split {split!r}")
    width = window_length(ctx, length)
    times = np.asarray(ctx.split_indices[split])
    if times.min() < width - 1:
        raise ValueError("an origin has less history than the window needs")
    horizon_max = study.config.horizon_max
    clean = ctx.eval_clean[times[:, None] + np.arange(1 - width, 1)]
    unit = make_rng(
        study.config.seed, ctx.spec.name, ctx.embed_dim, split, FILL_LABEL
    ).standard_normal((len(times), n_draws, width))
    shared = study.unit_noise(ctx, split, "eval", n_draws, ctx.embed_dim)
    for column in range(ctx.embed_dim):
        unit[:, :, width - 1 - column * ctx.delay] = shared[:, :, column]
    verify = study.unit_noise(ctx, split, "verify", n_draws, horizon_max)
    future = ctx.eval_clean[times[:, None] + np.arange(1, horizon_max + 1)]
    return EvalOrigins(
        seed_id=seed_id,
        system=ctx.spec.name,
        split=split,
        partition=PARTITIONS[split],
        times=times,
        windows=clean[:, None, :] + noise * unit,
        future_clean=future,
        verify_noise=noise * verify,
        noise=noise,
        delay=ctx.delay,
        embed_dim=ctx.embed_dim,
    )


def training_series(
    ctx: SystemContext, noise: float, size: int, horizon_max: int
) -> np.ndarray:
    """Return the noisy library series that the analog forecaster (CP) sees.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size ``n_lib`` (points).
    horizon_max : int
        Largest forecast horizon (steps).

    Returns
    -------
    np.ndarray
        The first ``history + size + horizon_max`` noisy values. Here
        ``history`` is ``(D - 1) tau`` (steps).

    Raises
    ------
    ValueError
        If the stored library has fewer values than that.
    """
    length = ctx.history + size + horizon_max
    if length > len(ctx.library_clean):
        raise ValueError("library segment too short for requested size")
    return (
        ctx.library_clean[:length] + noise * ctx.library_unit_noise[:length]
    )
