"""Fit and run a next-generation reservoir computing (NGRC) forecaster.

An NGRC is a model-free forecaster. It regresses the next step of a series
on polynomial features of delayed samples. The features, target and loop
follow docs/agent/notes/rq5/ngrc-spec.md, which cites Gauthier et al.,
Nat. Commun. 12, 5564 (2021) ([G]). The *taps* ``R_t, R_{t-s}, ...,
R_{t-(k-1)s}`` of a scalar or vector series ``R`` are rescaled. They expand
into the unique monomials, or Chebyshev products, of total degree at most
``degree``. The target is the rescaled *increment* ``R_{t+1} - R_t``.

There are two modes:

* ``"pipeline"`` rescales the taps to [-1, 1], centers the features and the
  target, and does not penalize the intercept. With ``odd_only``, it keeps
  odd degrees only, with no centering and no intercept. It then rescales
  symmetrically about a given center ``c``, with the half-width
  ``max|R - c|`` on the training series.
* ``"reference"`` is the mode of [G]: no rescaling, a penalized constant
  feature, no centering, and the penalty ``alpha`` on the sum (not the
  mean) of the squared residuals.

The rollout never clamps the state. ``count_excursions`` and
``count_nonfinite`` count the excursions out of the training range and the
non-finite values.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Sequence

import numpy as np

from lpcstudy.rq5.origins import EvalOrigins

# Polynomial bases of the features.
BASES = ("monomial", "chebyshev")
# Fit modes: the mode of this study, and the mode of [G].
MODES = ("pipeline", "reference")


@dataclass(frozen=True)
class NgrcConfig:
    """Hold the structure and the ridge penalty of one NGRC.

    Attributes
    ----------
    k : int
        Number of taps.
    s : int
        Spacing of the taps (steps).
    degree : int
        Maximum total degree ``m`` of the features.
    basis : str
        ``"monomial"`` or ``"chebyshev"``.
    odd_only : bool
        True to keep odd degrees only, with no centering and no intercept.
    alpha : float
        Ridge penalty (dimensionless). In ``"pipeline"`` mode, the fit
        multiplies it by the sample count.
    mode : str
        ``"pipeline"`` or ``"reference"`` (the mode of [G]).
    unit_scale : float
        Fixed divisor of the series in reference mode, in series units. The
        value 1.0 is the mode of [G] as written: no rescaling. It does not
        depend on the data.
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
        """Make sure that the fields are valid.

        Raises
        ------
        ValueError
            If ``k``, ``s`` or ``degree`` is below 1, ``basis`` or ``mode``
            is unknown, ``alpha`` is negative, or ``unit_scale`` is not
            positive. Also if ``unit_scale`` is not 1.0 outside reference
            mode, or if ``odd_only`` is True in reference mode.
        """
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
        """Return the window length ``(k - 1) s + 1`` that the model reads.

        The length is in steps.
        """
        return (self.k - 1) * self.s + 1


@dataclass(frozen=True)
class NgrcModel:
    """Hold a fitted NGRC.

    In the shapes, ``d`` is the number of series components and ``F`` the
    number of features.

    Attributes
    ----------
    config : NgrcConfig
        Structure and the ``alpha`` of the fit.
    center, halfwidth : np.ndarray
        Rescaling center and half-width of each component, ``(d,)``, in
        series units.
    weights : np.ndarray
        Feature weights, ``(F, d)``, in rescaled increment units.
    intercept : np.ndarray
        Intercept, ``(d,)``, in rescaled increment units.
    vector : bool
        True if the series had a component axis.
    """

    config: NgrcConfig
    center: np.ndarray
    halfwidth: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray
    vector: bool

    @property
    def dim(self) -> int:
        """Return the number of series components ``d``."""
        return int(self.center.shape[0])


@lru_cache(maxsize=64)
def _exponents(inputs: int, degree: int, odd_only: bool, constant: bool) -> np.ndarray:
    """Return the exponent table of the features, one row for each feature.

    Column ``j`` is the exponent of input ``j``. The rows are the optional
    constant, then the unique monomials by increasing total degree. With
    ``odd_only``, only odd total degrees occur. The table is read-only.
    """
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
    """Return True if the features include a constant (reference mode)."""
    return config.mode == "reference"


def _centers_fit(config: NgrcConfig) -> bool:
    """Return True if the fit centers the features and the target."""
    return config.mode == "pipeline" and not config.odd_only


def feature_count(config: NgrcConfig, components: int = 1) -> int:
    """Return the number of features ``F``.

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
        Rescaled taps, ``(..., k d)``, with all components of one tap
        together (dimensionless).

    Returns
    -------
    np.ndarray
        Features ``(..., F)``. The columns are the optional constant, then
        the unique monomials by increasing degree. A Chebyshev product has
        the same exponents as its monomial.

    Raises
    ------
    ValueError
        If the length of the last axis is not a multiple of ``k``.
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
        # Chebyshev recurrence: T_n(x) = 2 x T_(n-1)(x) - T_(n-2)(x).
        for order in range(2, config.degree + 1):
            power[..., order] = (
                2.0 * taps * power[..., order - 1] - power[..., order - 2]
            )
    out = np.ones(taps.shape[:-1] + (table.shape[0],))
    for column in range(inputs):
        out *= power[..., column, :][..., table[:, column]]
    return out


def _as_matrix(series: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the series as a ``(T, d)`` matrix, and True if it was 2-D.

    Raises
    ------
    ValueError
        If the series is not 1-D or 2-D.
    """
    array = np.asarray(series, dtype=np.float64)
    if array.ndim == 1:
        return array[:, None], False
    if array.ndim == 2:
        return array, True
    raise ValueError(f"series must be 1-D or 2-D, got shape {array.shape}")


def _scaler(
    config: NgrcConfig, matrix: np.ndarray, center: np.ndarray | float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rescaling center and half-width of each component.

    Reference mode uses center 0 and half-width ``unit_scale``. With
    ``odd_only``, the half-width is ``max|R - c|`` about the given center.
    Otherwise the range [min, max] of the series maps to [-1, 1].

    Raises
    ------
    ValueError
        If ``odd_only`` is True and ``center`` is None, or if a half-width
        is zero (a constant series).
    """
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
    """Return the window positions of the taps, the newest sample first."""
    return config.lookback - 1 - config.s * np.arange(config.k)


def fit_ridge(
    config: NgrcConfig,
    series: np.ndarray,
    alphas: Sequence[float] | None = None,
    center: np.ndarray | float | None = None,
) -> list[NgrcModel]:
    """Fit the ridge regression for each ``alpha`` from one SVD.

    The fit minimizes ``mean ||y - F W||^2 + alpha ||W||^2`` in
    ``"pipeline"`` mode and ``||y - F W||^2 + alpha ||W||^2`` in
    ``"reference"`` mode. Here ``y`` is the target, ``F`` the feature
    matrix and ``W`` the weights.

    Parameters
    ----------
    config : NgrcConfig
        Structure. Its ``alpha`` is used when ``alphas`` is omitted.
    series : np.ndarray
        Training series, ``(T,)`` or ``(T, d)``, for ``T`` samples.
    alphas : sequence of float, optional
        Penalties to fit (dimensionless).
    center : float or np.ndarray, optional
        Symmetry center ``c = -obs_mean / obs_scale``, necessary with
        ``odd_only``.

    Returns
    -------
    list of NgrcModel
        One model for each ``alpha``, in order.

    Raises
    ------
    ValueError
        If the series has non-finite values, gives fewer than 2 samples
        after the lookback, or has a zero rescaling half-width. Also if a
        penalty is negative, or if ``odd_only`` is True with no ``center``.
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
    # Ridge solution from the SVD F = U diag(sv) V^T, for each penalty:
    # W = V diag(sv / (sv^2 + scale alpha)) U^T y. A zero denominator
    # gives a zero factor.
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
    """Run the model forward from observed windows, with no clamping.

    Parameters
    ----------
    model : NgrcModel
        Fitted model.
    windows : np.ndarray
        Observed history ending at the origin, ``(..., W)`` or
        ``(..., W, d)``, with ``W`` at least the lookback. Only the last
        ``lookback`` samples are read.
    n_steps : int
        Number of steps to predict.

    Returns
    -------
    np.ndarray
        Predictions at steps 1 to ``n_steps``, ``(..., n_steps)`` or
        ``(..., n_steps, d)``, in the units of ``windows``. Values can be
        non-finite if the rollout diverges.

    Raises
    ------
    ValueError
        If the component count differs from that of the model, or if the
        window is shorter than the lookback.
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
    # A divergent rollout gives inf or NaN. count_nonfinite counts them.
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
    """Run the model from the noisy windows of a set of origins.

    An *origin* is a pair (test state, noise draw). The function reads only
    ``origins.windows``. The clean future and the verification noise never
    enter the prediction.

    Parameters
    ----------
    model, origins : NgrcModel, EvalOrigins
        Fitted model and evaluation origins.
    n_steps : int
        Number of steps to predict.

    Returns
    -------
    np.ndarray
        Predictions ``(n, E, n_steps)`` for ``n`` states and ``E`` draws,
        with a last component axis for a vector model.
    """
    return rollout(model, origins.windows, n_steps)


def count_excursions(model: NgrcModel, predictions: np.ndarray) -> np.ndarray:
    """Count the rollout steps out of the rescaling range of the model.

    The range is ``center +- halfwidth``. In pipeline mode it is the
    training range. In reference mode it is ``+- unit_scale``.

    Parameters
    ----------
    model : NgrcModel
        Fitted model.
    predictions : np.ndarray
        Output of :func:`rollout`.

    Returns
    -------
    np.ndarray
        For each rollout, the number of steps with a component out of the
        range. This count does not include non-finite values.
    """
    values = np.asarray(predictions, dtype=np.float64)
    if not model.vector:
        values = values[..., None]
    with np.errstate(invalid="ignore"):
        outside = np.abs(values - model.center) > model.halfwidth
    return outside.any(axis=-1).sum(axis=-1)


def count_nonfinite(predictions: np.ndarray) -> int:
    """Return the number of non-finite entries of a rollout.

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
