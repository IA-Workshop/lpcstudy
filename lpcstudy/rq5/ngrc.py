"""Next-generation reservoir computing forecaster (RQ5-03; AM-15, AM-16).

Features, target and loop follow ``docs/agent/notes/rq5/ngrc-spec.md``. Taps
``R_t, R_{t-s}, ..., R_{t-(k-1)s}`` of a scalar or vector series are rescaled
and expanded into unique monomials or Chebyshev products of total degree at
most ``degree``. The target is the rescaled increment ``R_{t+1} - R_t``.

Two modes exist. ``"pipeline"`` rescales the taps, centers features and
target, and leaves the intercept unpenalized. With ``odd_only`` (AM-15) it
instead uses no centering and no intercept, keeps odd degrees only, and
rescales symmetrically about a given center ``c`` with half-width
``max|R - c|`` on the training series. ``"reference"`` is the [G] mode of
AM-16: no rescaling, a penalized constant feature, no centering, and the
penalty ``alpha`` applied to the summed (not averaged) squared residual.

The rollout never clamps the state. Excursions outside the training range and
non-finite values are counted by :func:`count_excursions` and
:func:`count_nonfinite`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Sequence

import numpy as np

from lpcstudy.rq5.origins import EvalOrigins

BASES = ("monomial", "chebyshev")
MODES = ("pipeline", "reference")


@dataclass(frozen=True)
class NgrcConfig:
    """Structure and regularization of one NGRC.

    Attributes
    ----------
    k : int
        Number of taps.
    s : int
        Spacing of the taps in steps.
    degree : int
        Maximum total degree ``m``.
    basis : str
        ``"monomial"`` or ``"chebyshev"``.
    odd_only : bool
        Keep odd degrees only, with no centering and no intercept (AM-15).
    alpha : float
        Ridge penalty. Multiplied by the sample count in ``"pipeline"`` mode.
    mode : str
        ``"pipeline"`` or ``"reference"`` ([G] mode, AM-16).
    unit_scale : float
        Fixed divisor of the series in reference mode (1.0 is AM-16 as
        written: no rescaling). It is not data dependent.
    """

    k: int
    s: int
    degree: int
    basis: str = "monomial"
    odd_only: bool = False
    alpha: float = 1e-6
    mode: str = "pipeline"
    unit_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.k < 1 or self.s < 1 or self.degree < 1:
            raise ValueError("k, s and degree must be at least 1")
        if self.basis not in BASES:
            raise ValueError(f"basis must be one of {BASES}, got {self.basis!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.alpha < 0.0:
            raise ValueError("alpha must be non-negative")
        if self.unit_scale <= 0.0:
            raise ValueError("unit_scale must be positive")
        if self.unit_scale != 1.0 and self.mode != "reference":
            raise ValueError("unit_scale applies to reference mode only")
        if self.mode == "reference" and self.odd_only:
            raise ValueError("odd_only is not defined in reference mode")

    @property
    def lookback(self) -> int:
        """Window length ``(k - 1) s + 1`` the model reads."""
        return (self.k - 1) * self.s + 1


@dataclass(frozen=True)
class NgrcModel:
    """A fitted NGRC.

    Attributes
    ----------
    config : NgrcConfig
        Structure and the ``alpha`` used.
    center : np.ndarray
        Rescaling center per component, ``(d,)``.
    halfwidth : np.ndarray
        Rescaling half-width per component, ``(d,)``.
    weights : np.ndarray
        Feature weights in rescaled increment units, ``(F, d)``.
    intercept : np.ndarray
        Intercept in rescaled increment units, ``(d,)``.
    vector : bool
        Whether the series had a component axis.
    """

    config: NgrcConfig
    center: np.ndarray
    halfwidth: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray
    vector: bool

    @property
    def dim(self) -> int:
        """Number of series components."""
        return int(self.center.shape[0])


@lru_cache(maxsize=64)
def _exponents(inputs: int, degree: int, odd_only: bool, constant: bool) -> np.ndarray:
    degrees = range(1, degree + 1)
    if odd_only:
        degrees = range(1, degree + 1, 2)
    rows: list[np.ndarray] = []
    if constant:
        rows.append(np.zeros(inputs, dtype=np.int64))
    for total in degrees:
        for combo in combinations_with_replacement(range(inputs), total):
            rows.append(np.bincount(combo, minlength=inputs))
    table = np.asarray(rows, dtype=np.int64).reshape(len(rows), inputs)
    table.setflags(write=False)
    return table


def _uses_constant(config: NgrcConfig) -> bool:
    return config.mode == "reference"


def _centers_fit(config: NgrcConfig) -> bool:
    return config.mode == "pipeline" and not config.odd_only


def feature_count(config: NgrcConfig, components: int = 1) -> int:
    """Return the number of features.

    Parameters
    ----------
    config : NgrcConfig
        Structure.
    components : int
        Series components ``d``.

    Returns
    -------
    int
        Feature count, including the constant in reference mode.
    """
    table = _exponents(
        config.k * components, config.degree, config.odd_only, _uses_constant(config)
    )
    return int(table.shape[0])


def feature_map(config: NgrcConfig, taps: np.ndarray) -> np.ndarray:
    """Expand rescaled taps into features.

    Parameters
    ----------
    config : NgrcConfig
        Structure.
    taps : np.ndarray
        Rescaled taps, ``(..., k d)``, tap-major.

    Returns
    -------
    np.ndarray
        Features ``(..., F)``. Columns are the optional constant, then the
        unique monomials (or Chebyshev products with the same exponent
        multiset) by increasing degree.
    """
    taps = np.asarray(taps, dtype=np.float64)
    inputs = taps.shape[-1]
    if inputs % config.k:
        raise ValueError(f"last axis {inputs} is not a multiple of k={config.k}")
    table = _exponents(inputs, config.degree, config.odd_only, _uses_constant(config))
    power = np.empty(taps.shape + (config.degree + 1,))
    power[..., 0] = 1.0
    if config.basis == "monomial":
        for order in range(1, config.degree + 1):
            power[..., order] = power[..., order - 1] * taps
    else:
        if config.degree >= 1:
            power[..., 1] = taps
        for order in range(2, config.degree + 1):
            power[..., order] = (
                2.0 * taps * power[..., order - 1] - power[..., order - 2]
            )
    out = np.ones(taps.shape[:-1] + (table.shape[0],))
    for column in range(inputs):
        out *= power[..., column, :][..., table[:, column]]
    return out


def _as_matrix(series: np.ndarray) -> tuple[np.ndarray, bool]:
    array = np.asarray(series, dtype=np.float64)
    if array.ndim == 1:
        return array[:, None], False
    if array.ndim == 2:
        return array, True
    raise ValueError(f"series must be 1-D or 2-D, got shape {array.shape}")


def _scaler(
    config: NgrcConfig, matrix: np.ndarray, center: np.ndarray | float | None
) -> tuple[np.ndarray, np.ndarray]:
    width = matrix.shape[1]
    if config.mode == "reference":
        return np.zeros(width), np.full(width, config.unit_scale)
    if config.odd_only:
        if center is None:
            raise ValueError("odd_only needs the symmetry center c (AM-15)")
        mid = np.broadcast_to(np.asarray(center, dtype=np.float64), (width,)).copy()
        half = np.max(np.abs(matrix - mid), axis=0)
    else:
        low, high = matrix.min(axis=0), matrix.max(axis=0)
        mid, half = 0.5 * (low + high), 0.5 * (high - low)
    if np.any(half <= 0.0):
        raise ValueError("series is constant: the rescaling half-width is zero")
    return mid, half


def _tap_index(config: NgrcConfig) -> np.ndarray:
    return config.lookback - 1 - config.s * np.arange(config.k)


def fit_ridge(
    config: NgrcConfig,
    series: np.ndarray,
    alphas: Sequence[float] | None = None,
    center: np.ndarray | float | None = None,
) -> list[NgrcModel]:
    """Fit the ridge regression for every ``alpha`` from one SVD.

    Minimizes ``mean ||y - F W||^2 + alpha ||W||^2`` in ``"pipeline"`` mode
    and ``||y - F W||^2 + alpha ||W||^2`` in ``"reference"`` mode.

    Parameters
    ----------
    config : NgrcConfig
        Structure. Its ``alpha`` is used when ``alphas`` is omitted.
    series : np.ndarray
        Training series, ``(T,)`` or ``(T, d)``.
    alphas : sequence of float, optional
        Penalties to fit.
    center : float or np.ndarray, optional
        Symmetry center ``c = -obs_mean / obs_scale``, required with
        ``odd_only``.

    Returns
    -------
    list of NgrcModel
        One model per ``alpha``, in order.
    """
    matrix, vector = _as_matrix(series)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("training series has non-finite values")
    look = config.lookback
    count = matrix.shape[0] - look
    if count < 2:
        raise ValueError(f"series of {matrix.shape[0]} is too short for lookback {look}")
    penalties = (config.alpha,) if alphas is None else tuple(alphas)
    if any(value < 0.0 for value in penalties):
        raise ValueError("alphas must be non-negative")
    mid, half = _scaler(config, matrix, center)
    scaled = (matrix - mid) / half
    index = _tap_index(config)
    windows = np.stack([scaled[offset : offset + count] for offset in range(look)], axis=1)
    taps = windows[:, index, :].reshape(count, -1)
    target = scaled[look : look + count] - scaled[look - 1 : look - 1 + count]
    features = feature_map(config, taps)
    if _centers_fit(config):
        feature_mean, target_mean = features.mean(axis=0), target.mean(axis=0)
    else:
        feature_mean = np.zeros(features.shape[1])
        target_mean = np.zeros(target.shape[1])
    left, singular, right = np.linalg.svd(features - feature_mean, full_matrices=False)
    projected = left.T @ (target - target_mean)
    scale = count if config.mode == "pipeline" else 1
    models = []
    for value in penalties:
        denominator = singular**2 + scale * value
        shrink = np.divide(
            singular, denominator, out=np.zeros_like(singular), where=denominator > 0.0
        )
        weights = right.T @ (shrink[:, None] * projected)
        intercept = target_mean - feature_mean @ weights
        models.append(
            NgrcModel(
                config=replace(config, alpha=float(value)),
                center=mid,
                halfwidth=half,
                weights=weights,
                intercept=intercept,
                vector=vector,
            )
        )
    return models


def rollout(model: NgrcModel, windows: np.ndarray, n_steps: int) -> np.ndarray:
    """Roll the model forward from observed windows with no clamping.

    Parameters
    ----------
    model : NgrcModel
        Fitted model.
    windows : np.ndarray
        Observed history ending at the origin, ``(..., W)`` or
        ``(..., W, d)``, with ``W`` at least the lookback. Only the last
        ``lookback`` samples are read.
    n_steps : int
        Steps to predict.

    Returns
    -------
    np.ndarray
        Predictions at steps 1 to ``n_steps``, ``(..., n_steps)`` or
        ``(..., n_steps, d)``, in the units of ``windows``. Values may be
        non-finite when the rollout diverges.
    """
    config = model.config
    look = config.lookback
    array = np.asarray(windows, dtype=np.float64)
    if not model.vector:
        array = array[..., None]
    if array.shape[-1] != model.dim:
        raise ValueError(f"windows have {array.shape[-1]} components, model has {model.dim}")
    if array.shape[-2] < look:
        raise ValueError(f"window of {array.shape[-2]} is shorter than lookback {look}")
    lead = array.shape[:-2]
    state = ((array[..., -look:, :] - model.center) / model.halfwidth).reshape(-1, look, model.dim)
    index = _tap_index(config)
    out = np.empty((state.shape[0], n_steps, model.dim))
    with np.errstate(all="ignore"):
        for step in range(n_steps):
            taps = state[:, index, :].reshape(state.shape[0], -1)
            increment = feature_map(config, taps) @ model.weights + model.intercept
            new = state[:, -1, :] + increment
            out[:, step] = new
            state = np.concatenate([state[:, 1:], new[:, None, :]], axis=1)
    result = (out * model.halfwidth + model.center).reshape(lead + (n_steps, model.dim))
    return result if model.vector else result[..., 0]


def predict_origins(model: NgrcModel, origins: EvalOrigins, n_steps: int) -> np.ndarray:
    """Roll out from the noisy windows of a set of origins (O3).

    Only ``origins.windows`` is read. The clean future and the verification
    noise never enter the prediction.

    Parameters
    ----------
    model : NgrcModel
        Fitted model.
    origins : EvalOrigins
        Evaluation origins.
    n_steps : int
        Steps to predict.

    Returns
    -------
    np.ndarray
        Predictions ``(n, E, n_steps)`` (or with a trailing component axis).
    """
    return rollout(model, origins.windows, n_steps)


def count_excursions(model: NgrcModel, predictions: np.ndarray) -> np.ndarray:
    """Count rollout values outside the rescaled training range.

    Parameters
    ----------
    model : NgrcModel
        Fitted model.
    predictions : np.ndarray
        Output of :func:`rollout`.

    Returns
    -------
    np.ndarray
        Per rollout, the number of steps with any component beyond
        ``center +- halfwidth``. Non-finite values are not counted here.
    """
    values = np.asarray(predictions, dtype=np.float64)
    if not model.vector:
        values = values[..., None]
    with np.errstate(invalid="ignore"):
        outside = np.abs(values - model.center) > model.halfwidth
    return outside.any(axis=-1).sum(axis=-1)


def count_nonfinite(predictions: np.ndarray) -> int:
    """Count non-finite entries of a rollout.

    Parameters
    ----------
    predictions : np.ndarray
        Output of :func:`rollout`.

    Returns
    -------
    int
        Number of NaN or infinite entries.
    """
    return int(np.count_nonzero(~np.isfinite(np.asarray(predictions))))
