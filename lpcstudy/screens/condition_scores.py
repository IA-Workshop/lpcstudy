"""Score how well products of conditions explain the forecast error.

A score is the share of the state-to-state variation of the log error that a
prediction explains. No coefficient is fitted, except one constant offset.
"""

from __future__ import annotations

import numpy as np

from lpc.alignment.shares import explained_share, shapley_shares
from lpcstudy.screens.rules import alignment_rule, curvature_rule, gain_rule
from lpcstudy.screens.tables import usable_states


def score_horizon(
    values: dict[str, np.ndarray], horizon: int, noise: float
) -> dict:
    """Score both forecasters at one horizon.

    Parameters
    ----------
    values : dict[str, np.ndarray]
        The arrays of ``screen_system`` at this horizon, one value per state.
    horizon : int
        Forecast horizon (steps).
    noise : float
        Noise level (fraction of ``sigma_x``).
    """
    parts = _predictions(values, horizon, noise)
    keep = usable_states(list(parts.values()))
    logs = {k: np.log(v[keep]) for k, v in parts.items()}
    quantiles = np.quantile(np.exp(logs["alignment"]), [0.1, 0.5, 0.9])
    cell = {
        "dropped": int(np.sum(~keep)),
        "alignment_quantiles": [float(q) for q in quantiles],
        "curvature_median": float(np.median(np.exp(logs["curvature"]))),
        "physics": _score_physics(logs),
        "analog": _score_analog(logs),
    }
    return cell | {
        "alignment_useful": alignment_rule(cell),
        "gain_useful": gain_rule(cell),
        "curvature_useful": curvature_rule(cell),
    }


def _predictions(
    values: dict[str, np.ndarray], horizon: int, noise: float
) -> dict[str, np.ndarray]:
    """Return the measured errors, the conditions and the predicted errors."""
    observability, gain = values["observability"], values["gain"]
    physics_size = noise * observability * gain
    directional = values["physics_directional"]
    implied = np.exp(values["growth"] * horizon)
    return {
        "physics_error": values["physics_error"],
        "analog_error": values["analog_error"],
        "observability": observability,
        "gain": gain,
        "alignment": directional / physics_size,
        "curvature": values["curvature"],
        "physics_size": physics_size,
        "physics_directional": directional,
        "physics_rate": noise * observability * implied,
        "physics_curved": directional * np.sqrt(1.0 + values["curvature"] ** 2),
        "guess": values["physics_directional_guess"],
        # The copied analog value carries the noise of its own reading.
        "analog_size": np.hypot(values["mismatch"] * gain, noise),
        "analog_directional": np.hypot(values["analog_directional"], noise),
        "analog_rate": np.hypot(values["mismatch"] * implied, noise),
    }


def _score_physics(logs: dict[str, np.ndarray]) -> dict:
    """Score each prediction of the physics error, and share it out."""
    error = logs["physics_error"]
    scores = {
        name: explained_share(logs[key], error)
        for name, key in (
            ("without", "physics_size"),
            ("with_alignment", "physics_directional"),
            ("with_rate", "physics_rate"),
            ("with_curvature", "physics_curved"),
            ("with_alignment_at_estimate", "guess"),
        )
    }
    factors = ("observability", "gain", "alignment", "curvature")
    return scores | {
        "shares": shapley_shares({k: logs[k] for k in factors}, error)
    }


def _score_analog(logs: dict[str, np.ndarray]) -> dict:
    """Score each prediction of the analog error."""
    error = logs["analog_error"]
    return {
        "without": explained_share(logs["analog_size"], error),
        "with_alignment": explained_share(logs["analog_directional"], error),
        "with_rate": explained_share(logs["analog_rate"], error),
    }
