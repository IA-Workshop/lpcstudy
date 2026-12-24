"""Double the error clip, and compute the errors again."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lpc.forecast.clipping import DRAW_COLUMN, ERROR_CLIP
from lpc.forecast.moments import EnsembleMoments

# Rules whose mean squared error (MSE) for each state at ``H_ref`` is
# recomputed. The state-optimal rule ``A*`` feeds no verdict.
STATE_RULES: tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5", "A4o")


# The doubled clip, as pure functions.
def clipped_draws(handled: np.ndarray) -> np.ndarray:
    """Return the number of clipped PLP draws at ``H_ref`` for each state.

    A draw counts if its error is finite and beyond the clip, or not finite.

    Parameters
    ----------
    handled : np.ndarray
        The ``handled`` counters of the moments or evaluation draws, shape
        ``(n, len(DRAW_COUNTERS))`` for ``n`` states.

    Returns
    -------
    np.ndarray
        ``error_clips_plp_href + error_clips_nonfinite_href``, shape
        ``(n,)``, int64.
    """
    return (
        handled[:, DRAW_COLUMN["error_clips_plp_href"]]
        + handled[:, DRAW_COLUMN["error_clips_nonfinite_href"]]
    )


def perturb_moments(
    moments: EnsembleMoments, column: int, n_draws: int
) -> EnsembleMoments:
    """Return the oracle moments under the doubled clip.

    Only ``sq_plp`` and ``cross`` at ``column`` change, by the increments of
    the module docstring. ``sq_cp`` does not change (CP hypothesis). The
    first moment ``mean_plp``, the correlation fields and ``kept`` are NOT
    updated. So use the result only in ``oracle_weight``, ``curvature``,
    ``global_weight`` and ``regime_weight``, which read only the three
    second moments. A state with no clipped draw gets ``+ 0.0``, so it does
    not change bit for bit. The input does not change.

    Parameters
    ----------
    moments : EnsembleMoments
        Moments from ``ensemble_moments`` with a reference horizon, so they
        have ``handled`` and ``clip_cross_ref``.
    column : int
        Column of ``H_ref`` in the moment arrays.
    n_draws : int
        Number ``M`` of oracle draws for each state.

    Returns
    -------
    EnsembleMoments
        A copy with the new ``sq_plp`` and ``cross``.

    Raises
    ------
    ValueError
        If ``handled`` or ``clip_cross_ref`` is None: the moments are made
        by hand, or without a reference horizon.
    """
    # The 1e-300 curvature floors of oracle_weight, global_weight and
    # regime_weight are not counted for these moments, for this reason.
    # The curvature is c = E sq_cp - 2 E cross + E sq_plp. CP never clips
    # (checked in _block), so |e_C| <= L and |chi| <= L q / M. Thus the
    # doubled clip changes the curvature by
    # c' - c = 3 L^2 q / M - 2 L chi >= L^2 q / M >= 0, and with q = 0 the
    # curvature does not change bit for bit. So a floor binds under the
    # doubled clip only where it binds already, and the counters
    # curvature_floor and pooled_curvature_floor count those cases.
    if moments.handled is None or moments.clip_cross_ref is None:
        raise ValueError(
            "perturb_moments needs moments with handled and clip_cross_ref "
            "(built by ensemble_moments with a reference horizon)"
        )
    sq_plp, cross = moments.sq_plp.copy(), moments.cross.copy()
    sq_plp[:, column] = (
        sq_plp[:, column]
        + 3.0
        * ERROR_CLIP
        * ERROR_CLIP
        * clipped_draws(moments.handled)
        / n_draws
    )
    cross[:, column] = cross[:, column] + ERROR_CLIP * moments.clip_cross_ref
    return replace(moments, sq_plp=sq_plp, cross=cross)


def perturb_errors(plp_err: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Return the PLP errors under the doubled clip: ``e_P + sign * L``.

    Parameters
    ----------
    plp_err : np.ndarray
        Stored PLP errors at ``H_ref``, after the clip, any shape (units of
        sigma_x).
    sign : np.ndarray
        ``clip_sign_ref``, the same shape, with the values -1, 0 and +1.
        The value is 0 where the entry is not clipped.

    Returns
    -------
    np.ndarray
        A new array (units of sigma_x). The entries with ``sign == 0`` are
        equal to ``plp_err`` bit for bit.
    """
    return plp_err + ERROR_CLIP * sign


def rule_state_mse(
    weight: np.ndarray, cp_err: np.ndarray, plp_err: np.ndarray
) -> np.ndarray:
    """Return the MSE of an allocation rule for each state at one horizon.

    The expression is that of ``score_rules``. Thus the code can compare the
    recomputation with the stored baseline.

    Parameters
    ----------
    weight, cp_err, plp_err : np.ndarray
        The weight on CP (dimensionless) and the CP and PLP errors at
        ``H_ref`` (units of sigma_x). The shape is ``(n, E)`` for ``n``
        states and ``E`` evaluation draws.

    Returns
    -------
    np.ndarray
        ``mean_r (w e_C + (1 - w) e_P)^2`` over the draws ``r``, shape
        ``(n,)`` (squared error units).
    """

    err = weight * cp_err + (1 - weight) * plp_err
    return (err**2).mean(axis=1)
