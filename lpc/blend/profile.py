"""Estimate the four conditions from the signal alone, as one profile.

A *seed* is a source of forecast error: the *analog seed* of CP or the
*estimation seed* of PLP. A forecaster in use cannot measure a seed. A *proxy*
estimates it from observables as ``seed_hat^2 = a f^2 + b g^2``, with ``f`` a
feature from the data and ``g`` the scale of the noise floor:

* Analog seed: ``f = R nu_hat`` and ``g = rho nu_hat``. The local conditioning
  of the delay map takes the distance ``R`` to the nearest analog into state
  space (FW Lemma 1). The floor is proportional to ``rho nu`` (FW eq. 3.1).
* Estimation seed: ``f = rho nu_hat`` and ``g = rho``. The first term is the
  Cramer-Rao floor at the estimate, the smallest error of an unbiased estimator.
  The second is the remaining estimator error.

``FW`` is Mathematical Framework v2, as cited in
docs/study/methods_experimental_procedures_v2.md. Both terms scale with the
noise level ``rho``, so a proxy fitted at one noise level applies at another.
The blend weight depends on seed ratios, so relative accuracy is what matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, nnls

from lpc.forecast.evaluation import EvaluationDraws


def log_scale_fit(
    columns: list[np.ndarray], seed_sq: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """Fit ``seed^2 ~ sum_j c_j columns[j]`` by robust log-scale least squares.

    The columns are positive, with one value for each state. The coefficients
    are ``c = exp(x)``, so they stay positive. The vector ``x`` minimizes the
    ``soft_l1`` loss of ``ln(sum_j c_j columns[j]) - ln(seed^2)``. If the data
    do not support a term, its coefficient goes toward 0, but it reaches 0
    only in the limit (1e-16 to 1e-7 in the development runs).

    With two columns, this is the fit of :class:`SeedProxy` (v3, section 5).
    With one, it is the refit of a proxy with one term removed.

    Returns
    -------
    tuple[np.ndarray, int, int]
        The coefficients, and the ``nfev`` and ``status`` of the
        ``least_squares`` call.
    """
    scale = np.median(seed_sq)
    design = np.column_stack(columns) / scale
    coef, _ = nnls(design, seed_sq / scale)
    # The floor 1e-6 only sets an initial value.
    start = np.log(np.maximum(coef, 1e-6))
    log_seed = np.log(seed_sq / scale)

    def residual(log_coef: np.ndarray) -> np.ndarray:
        """Return the log residuals for log coefficients ``log_coef``."""
        # The 1e-300 cannot bind, because every design row is positive.
        return np.log(design @ np.exp(log_coef) + 1e-300) - log_seed

    sol = least_squares(residual, start, loss="soft_l1")
    return np.exp(sol.x), int(sol.nfev), int(sol.status)


@dataclass
class SeedProxy:
    """Hold a deployable estimate of one seed, fitted from observables.

    The module docstring gives the formula, and ``log_scale_fit`` the
    coefficients. ``nfev`` and ``status`` record where the fit stopped. They
    change no coefficient, and they are None for a hand-built proxy.
    """

    slope: float
    """Coefficient ``a`` (dimensionless)."""

    floor: float
    """Coefficient ``b`` (dimensionless)."""

    nfev: int | None = None
    """Function evaluations of ``least_squares``."""

    status: int | None = None
    """Termination status of ``least_squares``.

    Status 1 to 4 means a tolerance was met, 0 the evaluation limit. A changed
    stopping test can move a coefficient by up to about ``sqrt(ftol)``."""

    @classmethod
    def fit(
        cls,
        feature_sq: np.ndarray,
        floor_sq: np.ndarray,
        seed_sq: np.ndarray,
    ) -> "SeedProxy":
        """Fit the two coefficients on the construction states.

        Each array has one value for each state: the squared feature (median
        over draws), the squared floor scale and the oracle squared seed.
        """
        (slope, floor), nfev, status = log_scale_fit(
            [feature_sq, floor_sq], seed_sq
        )
        return cls(
            slope=float(slope),
            floor=float(floor),
            nfev=nfev,
            status=status,
        )

    def predict(
        self, feature: np.ndarray, floor_scale: np.ndarray | float
    ) -> np.ndarray:
        """Return the seed estimate for a feature and a floor scale."""
        return np.sqrt(
            self.slope * feature**2 + self.floor * np.square(floor_scale)
        )


@dataclass
class ProfileProxies:
    """Hold the two seed proxies that define the deployable profile.

    ``analog`` estimates ``epsilon_s`` and ``estimation`` estimates
    ``delta``. ``nu_cap`` is the *winsorization* cap of ``nu_hat``: each value
    above it is replaced by it. The cap is the 99th percentile on the
    construction split. It guards against rare estimates that did not
    converge.
    """

    analog: SeedProxy
    estimation: SeedProxy
    nu_cap: float

    @staticmethod
    def features(
        distance: np.ndarray,
        nu_hat: np.ndarray,
        noise: float,
        nu_cap: float,
    ) -> dict[str, np.ndarray]:
        """Return the features and floor scales of both proxies.

        The keys are ``analog_f``, ``analog_g``, ``est_f`` and ``est_g``.
        ``nu_hat`` is capped at ``nu_cap`` first.
        """
        nu = np.minimum(nu_hat, nu_cap)
        return {
            "analog_f": distance * nu,
            "analog_g": noise * nu,
            "est_f": noise * nu,
            "est_g": np.full_like(nu, noise),
        }

    @classmethod
    def fit(
        cls,
        distance: np.ndarray,
        nu_hat: np.ndarray,
        analog_seed: np.ndarray,
        est_seed: np.ndarray,
        noise: float,
    ) -> "ProfileProxies":
        """Fit both proxies on the construction states.

        ``distance`` and ``nu_hat`` have one value for each (state, draw),
        ``(n, E)``. The oracle seeds have one value for each state. ``noise``
        is ``rho`` (fraction of sigma_x).
        """
        cap = float(np.quantile(nu_hat, 0.99))
        f = cls.features(distance, nu_hat, noise, cap)
        med = {k: np.median(v**2, axis=1) for k, v in f.items()}
        return cls(
            analog=SeedProxy.fit(
                med["analog_f"], med["analog_g"], analog_seed**2
            ),
            estimation=SeedProxy.fit(med["est_f"], med["est_g"], est_seed**2),
            nu_cap=cap,
        )

    def seeds(
        self, ev: EvaluationDraws, noise: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the deployable seeds ``(eps_hat, delta_hat)``.

        Each has the shape ``(n, E)``. ``noise`` is ``rho`` (fraction of
        sigma_x).
        """
        f = self.features(ev.distance, ev.est_nu, noise, self.nu_cap)
        return (
            self.analog.predict(f["analog_f"], f["analog_g"]),
            self.estimation.predict(f["est_f"], f["est_g"]),
        )


NOISE_SENS_FLOOR: float = 1e-2
"""Constant added to the noise sensitivity before its logarithm in the profile.

It keeps the logarithm finite when the retrieval never changes."""


def deployable_profile(
    ev: EvaluationDraws,
    proxies: ProfileProxies,
    noise: float,
    steps_per_lyapunov: int,
) -> np.ndarray:
    """Build the deployable four-number LPC profile of each state, (n, E, 4).

    The profile holds the four local predictability conditions, as they are
    known from the signal (dimensionless):

    * ``ln(eps_hat / rho)``: the analog seed;
    * ``ln(delta_hat / rho)``: the estimation seed;
    * ``Lambda_hat / lambda_max``: the separation rate of near states, with
      ``lambda_max = 1 / steps_per_lyapunov`` per step;
    * ``ln(N_hat + NOISE_SENS_FLOOR)``: the sensitivity of the analog
      retrieval to observation noise.

    ``noise`` is the noise level ``rho`` (fraction of sigma_x).
    """
    eps_hat, delta_hat = proxies.seeds(ev, noise)
    return np.stack(
        [
            np.log(eps_hat / noise),
            np.log(delta_hat / noise),
            ev.growth_proxy * steps_per_lyapunov,
            np.log(ev.noise_sens + NOISE_SENS_FLOOR),
        ],
        axis=-1,
    )


def nu_cap_clip_count(est_nu: np.ndarray, nu_cap: float) -> int:
    """Count the estimates changed by the cap of :class:`ProfileProxies`.

    The cap changes exactly the entries with ``nu_hat > nu_cap``. On the
    construction split, the cap is the 99th percentile, so about 1% of the
    ``N`` entries change. With no ties, the count is exactly
    ``ceil(0.01 (N - 1))``. On other splits, the rate is only a diagnostic.
    The output key is ``nu_cap_clips``.
    """
    return int(np.sum(est_nu > nu_cap))
