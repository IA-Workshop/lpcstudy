"""Make delay vectors from one measured signal, and choose their spacing.

The study observes one number at each time step: the observable ``x`` of a
chaotic system, plus noise. A *delay vector* stacks past values of ``x``:
``(x_t, x_{t-tau}, ..., x_{t-(D-1) tau})``. By the delay-embedding theorem
of Takens, this vector can act as the hidden state of the system. The
analog forecaster (CP) copies the future of the nearest past delay vector.
The physics-based forecaster (PLP) fits a hidden state to a delay vector.

The public functions are:

* ``delay_vectors``: make the delay vectors.
* ``select_delay``: choose the spacing ``tau`` at the first minimum of the
  mutual information. The *mutual information* of two values measures how
  much one value tells about the other.
* ``autocorrelation_time``: find the lag at which the signal has mostly
  lost its correlation with itself. This lag sets how far apart two sampled
  states must be to count as independent.

``data.build_context`` calls ``select_delay`` and ``autocorrelation_time``
one time for each system.
"""


from __future__ import annotations

import numpy as np

MI_BINS = 32
"""Number of equal-count bins on each axis of the mutual-information
histogram."""


def delay_vectors(
    series: np.ndarray,
    indices: np.ndarray,
    delay: int,
    dim: int,
) -> np.ndarray:
    """Stack past values into delay vectors.

    The vector at time ``t`` is ``X_t = (x_t, x_{t-tau}, ...,
    x_{t-(D-1) tau})``, newest value first.

    Parameters
    ----------
    series : np.ndarray
        The signal, shape ``(T,)`` or ``(T, ...)``. Axis 0 is time in steps.
    indices : np.ndarray
        Times ``t`` of the vectors, each at least ``(D-1) tau`` (steps).
    delay, dim : int
        Delay ``tau`` between stacked values (steps), and the embedding
        dimension ``D``: the number of stacked values.

    Returns
    -------
    np.ndarray
        Delay vectors, shape ``(len(indices), D, ...)``.

    Raises
    ------
    ValueError
        If an index is less than ``(D-1) tau``.
    """
    indices = np.asarray(indices)
    if np.any(indices < (dim - 1) * delay):
        raise ValueError("delay vector requested without full history")
    lags = np.arange(dim) * delay
    return series[indices[:, None] - lags[None, :]]


def mutual_information(series: np.ndarray, lag: int) -> float:
    """Estimate the mutual information ``I(x_t; x_{t+lag})`` (nats).

    The value is zero for independent values. It increases as one value
    predicts the other better. The estimate comes from a two-dimensional
    histogram with ``MI_BINS`` quantile bins on each axis. Each bin holds
    the same number of points, so a change of scale has no effect.

    Parameters
    ----------
    series : np.ndarray
        The signal, shape ``(T,)``.
    lag : int
        Time separation, at least 1 (steps).

    Returns
    -------
    float
        Estimate of the mutual information (nats).
    """
    edges = np.quantile(series, np.linspace(0.0, 1.0, MI_BINS + 1))
    # Move the top edge up, so that the largest value falls in the last bin.
    edges[-1] += 1e-12
    codes = np.clip(
        np.searchsorted(edges, series, side="right") - 1,
        0,
        MI_BINS - 1,
    )
    first, second = codes[:-lag], codes[lag:]
    joint = np.zeros((MI_BINS, MI_BINS))
    np.add.at(joint, (first, second), 1.0)
    joint /= joint.sum()
    marg_a = joint.sum(axis=1, keepdims=True)
    marg_b = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    return float(
        np.sum(joint[mask] * np.log(joint[mask] / (marg_a @ marg_b)[mask]))
    )


def select_delay(series: np.ndarray, max_lag: int) -> int:
    """Choose the delay at the first minimum of the mutual information.

    At a good delay, ``x_{t-tau}`` adds new information to ``x_t``. Thus the
    mutual information between them is low. The function computes it for
    the lags ``1..max_lag`` and smooths it with a 3-point moving average.
    The average removes false minima from histogram noise.

    Parameters
    ----------
    series : np.ndarray
        The signal, shape ``(T,)``.
    max_lag : int
        Largest lag to examine (steps).

    Returns
    -------
    int
        Lag of the first local minimum of the smoothed curve (steps). If the
        curve has no local minimum, the lag of its global minimum.
    """
    raw = np.array(
        [mutual_information(series, lag) for lag in range(1, max_lag + 1)]
    )
    values = np.convolve(
        np.pad(raw, 1, mode="edge"),
        np.ones(3) / 3.0,
        mode="valid",
    )
    for k in range(1, len(values) - 1):
        if values[k] < values[k - 1] and values[k] <= values[k + 1]:
            return k + 1
    return int(np.argmin(values)) + 1


def autocorrelation_time(series: np.ndarray, max_lag: int) -> int:
    """Return the first lag at which the autocorrelation envelope is below 1/e.

    The autocorrelation function (ACF) at lag ``k`` is the correlation of
    ``x_t`` and ``x_{t+k}``. The ACF of an oscillating signal, such as
    Rossler, crosses zero early and then increases again. Thus the function
    uses the *envelope* ``max_{k <= j <= max_lag} |ACF(j)|``: the largest
    size of the ACF at lag ``k`` or later. The limit ``1/e`` is about 0.37.

    Parameters
    ----------
    series : np.ndarray
        The signal, shape ``(T,)``.
    max_lag : int
        Largest lag to examine (steps). The function returns it if the
        envelope does not go below ``1/e``.

    Returns the autocorrelation time (steps).
    """
    centered = series - series.mean()
    # Zero-pad to a power of two of at least 2 T, so that the FFT gives the
    # linear (not circular) autocorrelation.
    n_fft = 1 << int(np.ceil(np.log2(2 * len(centered))))
    spectrum = np.fft.rfft(centered, n_fft)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), n_fft)[: max_lag + 1]
    acf /= acf[0]
    envelope = np.maximum.accumulate(np.abs(acf)[::-1])[::-1]
    below = np.nonzero(envelope < np.exp(-1.0))[0]
    return int(below[0]) if below.size else max_lag
