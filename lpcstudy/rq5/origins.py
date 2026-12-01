"""Evaluation origins with matched noisy histories (AM-4).

Both methods read the same noisy values at the positions they share. Column
``j`` of the existing evaluation noise sits at offset ``-j tau`` of the window,
so ``windows[..., length - 1 - j * tau]`` equals the evaluation draw's input
``j`` bitwise. The other positions take noise from one stream labeled
``"rq5-window-fill"``. Verification noise is the existing ``"verify"`` stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.data import SystemContext, make_rng
from lpcstudy.pipeline import Study

PARTITIONS: dict[str, str] = {
    "construction": "train",
    "calibration": "validation",
    "test": "heldout",
}
FILL_LABEL = "rq5-window-fill"


@dataclass(frozen=True)
class EvalOrigins:
    """Origins of one split with their noisy histories and clean futures.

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
        Origin indices into the evaluation trajectory, ``(n,)``.
    windows : np.ndarray
        Noisy normalized observations ending at each origin, ``(n, E, W)``.
    future_clean : np.ndarray
        Noise-free observations at steps 1 to ``H_max``, ``(n, H_max)``.
    verify_noise : np.ndarray
        Verification noise, scaled by ``noise``, ``(n, E, H_max)``.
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
    """Return the window length, checking it against the allowed range.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    length : int, optional
        Requested length. Defaults to ``(D - 1) tau + 1``.

    Returns
    -------
    int
        The length ``W``.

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
        Supplies the master seed and the shared unit noise.
    ctx : SystemContext
        System context.
    split : str
        A key of ``PARTITIONS``.
    noise : float
        Noise level ``rho`` as a fraction of ``sigma_x``.
    n_draws : int
        Noise draws ``E`` per origin.
    length : int, optional
        Window length ``W``; see ``window_length``.
    seed_id : str, optional
        Recorded on the result.

    Returns
    -------
    EvalOrigins
        The origins.

    Raises
    ------
    ValueError
        For an unknown split, a bad length, or an origin without enough
        history for the window.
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
    """Return the noisy library series that the analog forecaster sees.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    noise : float
        Noise level as a fraction of ``sigma_x``.
    size : int
        Library size ``n_lib``.
    horizon_max : int
        Largest forecast horizon.

    Returns
    -------
    np.ndarray
        The first ``history + size + horizon_max`` noisy values.

    Raises
    ------
    ValueError
        If the stored library is too short.
    """
    length = ctx.history + size + horizon_max
    if length > len(ctx.library_clean):
        raise ValueError("library segment too short for requested size")
    return (
        ctx.library_clean[:length] + noise * ctx.library_unit_noise[:length]
    )
