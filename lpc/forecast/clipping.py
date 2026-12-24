"""Limit very large forecast errors, and count each change."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ERROR_CLIP: float = 10.0
"""Clip level of a forecast error (units of sigma_x).

The clip keeps a rare blow-up of an off-attractor estimate from dominating
a second moment. The clip is part of the estimand (v3, section 4).
"""


DRAW_COUNTERS: tuple[str, ...] = (
    "invariant_mean_replacements",
    "nu_replacements",
    "gain_replacements",
    "gain_floor",
    "error_clips_plp_href",
    "error_clips_nonfinite_href",
    "lm_nonfinite_cost",
    "lm_nonfinite_jacobian",
)
"""Names of the columns of the ``handled`` array, one row for each state.

Each column counts (state, draw) pairs. A column does not change when a
caller keeps only some states or only some horizons. The first four columns
do not depend on the horizon: they count events of an estimate or of its
gains. The next two are taken at the reference horizon ``H_ref``, which
every horizon set contains. Only ``evaluation_draws`` fills the ``gain_*``
columns. The last two do not depend on the horizon. They count the
estimates where the Levenberg-Marquardt refinement of the state estimate
met a non-finite cost, or set a non-finite Jacobian entry to zero, at least
one time.
"""

ENTRY_COUNTERS: tuple[str, ...] = (
    "error_clips_cp",
    "error_clips_plp",
    "error_clips_nonfinite",
)
"""Names of the totals over the (state, draw, horizon) error entries.

The totals depend on the horizon set, so they are not columns of
``handled``. Each subset of states or horizons drops them
(``clip_entries``).
"""

DRAW_COLUMN: dict[str, int] = {name: i for i, name in enumerate(DRAW_COUNTERS)}
"""Column index in ``handled`` of each name in ``DRAW_COUNTERS``."""


@dataclass(frozen=True)
class ClipMasks:
    """Hold the error entries that ``clip_errors`` clipped.

    The masks use the errors before the clip.

    Attributes
    ----------
    cp, plp, nonfinite : np.ndarray
        Boolean arrays with the shape of the errors. ``cp`` marks a CP error
        with ``|e| > clip``. ``plp`` marks a finite PLP error with
        ``|e| > clip``. ``nonfinite`` marks a PLP error that is NaN or
        infinite. NaN and +inf become ``+clip``, -inf becomes ``-clip``. The
        three masks are disjoint. An error of exactly ``+-clip`` is in none.
    """

    cp: np.ndarray
    plp: np.ndarray
    nonfinite: np.ndarray

    def counts(self) -> dict[str, int]:
        """Return the entry counts and their sum ``error_clips``."""
        out = {
            "error_clips_cp": int(self.cp.sum()),
            "error_clips_plp": int(self.plp.sum()),
            "error_clips_nonfinite": int(self.nonfinite.sum()),
        }
        out["error_clips"] = sum(out.values())
        return out


def clip_errors(
    cp: np.ndarray,
    plp: np.ndarray,
    truth: np.ndarray,
    clip: float = ERROR_CLIP,
) -> tuple[np.ndarray, np.ndarray, ClipMasks]:
    """Return the errors against the noise-free truth, clipped and counted.

    The CP error is ``np.clip`` of ``cp - truth``. For the PLP error,
    ``nan_to_num`` first sets NaN and +inf to ``+clip`` and -inf to
    ``-clip``, then ``np.clip`` applies. ``np.clip`` keeps a NaN CP error,
    so it is not counted and stays visible downstream. The clip is part of
    the estimand (v3, section 4), so the counts are reported only.

    Parameters
    ----------
    cp, plp : np.ndarray
        Forecasts, shape ``(n, M, nH)``: ``n`` states, ``M`` draws and
        ``nH`` horizons (units of sigma_x).
    truth : np.ndarray
        Noise-free truth, with a shape that broadcasts to the forecasts,
        such as ``(n, 1, nH)`` (units of sigma_x).
    clip : float, optional
        Clip level (units of sigma_x).

    Returns
    -------
    cp_err, plp_err : np.ndarray
        Clipped errors (units of sigma_x).
    masks : ClipMasks
        The clipped entries, found from the errors before the clip.
    """
    cp_raw = cp - truth
    plp_raw = plp - truth
    cp_err = np.clip(cp_raw, -clip, clip)
    plp_err = np.nan_to_num(plp_raw, nan=clip, posinf=clip, neginf=-clip)
    plp_err = np.clip(plp_err, -clip, clip)
    finite = np.isfinite(plp_raw)
    masks = ClipMasks(
        cp=np.abs(cp_raw) > clip,
        plp=finite & (np.abs(plp_raw) > clip),
        nonfinite=~finite,
    )
    return cp_err, plp_err, masks
