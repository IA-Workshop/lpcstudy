"""Estimate the four conditions from the signal alone, as one profile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, nnls

from lpc.forecast.evaluation import EvaluationDraws


def log_scale_fit(
    columns: list[np.ndarray], seed_sq: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """Fit ``seed^2 ~ sum_j c_j columns[j]`` by robust log-scale least squares.

    This is the fit of :class:`SeedProxy` (v3, section 5), for any number of
    non-negative terms. The coefficients are ``c = exp(x)``, so they stay
    positive. The vector ``x`` minimizes the ``soft_l1`` loss of the
    residuals ``ln(sum_j c_j columns[j]) - ln(seed^2)``. Both sides are
    divided by the median of ``seed^2``. The start is the non-negative least
    squares (NNLS) solution, floored at ``1e-6`` under its logarithm. With
    two columns, the result is bit for bit that of the original proxy fit.
    With one column, it is the refit of a proxy with one term removed.

    If the data do not support a term, its coefficient goes toward 0.
    ``exp(x)`` reaches 0 only in the limit, so the coefficient is a small
    positive number (1e-16 to 1e-7 in the development runs), not exactly 0.

    Parameters
    ----------
    columns : list[np.ndarray]
        Design columns, each of shape ``(n,)`` and positive.
    seed_sq : np.ndarray
        Oracle squared seed per state, shape ``(n,)``.

    Returns
    -------
    tuple[np.ndarray, int, int]
        The coefficients (shape ``(len(columns),)``), and the ``nfev`` and
        ``status`` of the ``least_squares`` call.
    """
    scale = np.median(seed_sq)
    design = np.column_stack(columns) / scale
    coef, _ = nnls(design, seed_sq / scale)
    start = np.log(np.maximum(coef, 1e-6))
    log_seed = np.log(seed_sq / scale)

    def residual(log_coef: np.ndarray) -> np.ndarray:
        """Return the log residuals for log coefficients ``log_coef``."""
        return np.log(design @ np.exp(log_coef) + 1e-300) - log_seed

    sol = least_squares(residual, start, loss="soft_l1")
    return np.exp(sol.x), int(sol.nfev), int(sol.status)


@dataclass
class SeedProxy:
    """Hold a deployable estimate of one seed, fitted from observables.

    A *seed* is a source of forecast error: the *analog seed* of CP or the
    *estimation seed* of PLP. The estimate is
    ``seed_hat^2 = a f^2 + b g^2``, with ``f`` a feature from the data and
    ``g`` the scale of the noise floor. ``FW`` is Mathematical Framework v2,
    as cited in docs/study/methods_experimental_procedures_v2.md.

    * Analog seed: ``f = R nu_hat`` and ``g = rho nu_hat``. By FW Lemma 1,
      the local conditioning of the delay map takes the distance ``R`` to the
      nearest analog into state space. By FW eq. 3.1, the floor is
      proportional to ``rho nu``.
    * Estimation seed: ``f = rho nu_hat`` and ``g = rho``. The first term is
      the Cramer-Rao floor at the estimate, the smallest error of an
      unbiased estimator. The second is the remaining estimator error.

    Both terms scale with the noise level ``rho``, so a proxy fitted at one
    noise level applies at another. The blend weight depends on seed ratios,
    so relative accuracy is what matters. ``log_scale_fit`` gives ``(a, b)``.

    Attributes
    ----------
    slope, floor : float
        Coefficients ``a`` and ``b`` (dimensionless).
    nfev, status : int or None
        Function evaluations and termination status of ``least_squares``.
        Status 1 to 4 means a tolerance was met, 0 the evaluation limit. A
        changed stopping test can move a coefficient by up to about
        ``sqrt(ftol)``. These record where the fit stopped and change no
        coefficient. None for a hand-built proxy.

    Notes
    -----
    Two floors are not data handling. The ``1e-6`` under the logarithm of
    the start is only an initial value. The ``1e-300`` in the logarithm of
    the residual cannot bind, because every design row is positive. The
    floor columns are ``rho^2 nu^2 > 0`` and ``rho^2 > 0``.
    """

    slope: float
    floor: float
    nfev: int | None = None
    status: int | None = None

    @classmethod
    def fit(
        cls,
        feature_sq: np.ndarray,
        floor_sq: np.ndarray,
        seed_sq: np.ndarray,
    ) -> "SeedProxy":
        """Fit the two coefficients on the construction states.

        Parameters
        ----------
        feature_sq : np.ndarray
            Squared feature per state (median over draws), shape ``(n,)``.
        floor_sq : np.ndarray
            Squared floor scale per state, shape ``(n,)``.
        seed_sq : np.ndarray
            Oracle squared seed per state, shape ``(n,)``.

        Returns
        -------
        SeedProxy
            The fitted proxy.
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

    Attributes
    ----------
    analog, estimation : SeedProxy
        Proxies of ``epsilon_s`` (the analog seed) and ``delta`` (the
        estimation seed).
    nu_cap : float
        Winsorization cap of ``nu_hat``: the 99th percentile on the
        construction split. *Winsorization* replaces each value above the
        cap with the cap. It guards against rare estimates that did not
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

        Parameters
        ----------
        distance, nu_hat : np.ndarray
            Recurrence distance and ``nu(s_hat)`` per (state, draw), shape
            ``(n, E)``.
        analog_seed, est_seed : np.ndarray
            Oracle seeds per state, shape ``(n,)``.
        noise : float
            Noise level ``rho`` (fraction of sigma_x).

        Returns
        -------
        ProfileProxies
            The fitted proxies.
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


# Constant c added to the noise sensitivity before its logarithm in the
# profile (dimensionless).
NOISE_SENS_FLOOR: float = 1e-2


def deployable_profile(
    ev: EvaluationDraws,
    proxies: ProfileProxies,
    noise: float,
    steps_per_lyapunov: int,
) -> np.ndarray:
    """Build the deployable four-number LPC profile of each state.

    The *LPC profile* is the deployable profile of the four local
    predictability conditions: recurrence, observability, instability and
    noise sensitivity. Here it is ``F_hat = (ln eps_hat/rho,
    ln delta_hat/rho, Lambda_hat/lambda_max, ln(N_hat + c))``. The terms are
    the analog seed, the estimation seed, the separation rate of near
    states, and the sensitivity of analog retrieval to observation noise.
    The constant ``c = NOISE_SENS_FLOOR`` keeps the last logarithm finite
    when retrieval never changes.

    Parameters
    ----------
    ev : EvaluationDraws
        Evaluation draws with deployable features.
    proxies : ProfileProxies
        Seed proxies.
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    steps_per_lyapunov : int
        Steps per Lyapunov time (``lambda_max = 1 / steps_per_lyapunov`` per
        step).

    Returns
    -------
    np.ndarray
        Profile, shape ``(n, E, 4)`` (dimensionless).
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

    ``ProfileProxies.features`` takes ``np.minimum(nu_hat, nu_cap)``. This
    changes exactly the entries with ``nu_hat > nu_cap``. An entry equal to
    the cap does not change. On the construction split, the cap is the 99th
    percentile, so about 1% of the ``N`` entries change. With no ties, the
    count is exactly ``ceil(0.01 (N - 1))``. On other splits, the rate is
    only a diagnostic. The output key is ``nu_cap_clips``.

    Parameters
    ----------
    est_nu : np.ndarray
        ``nu_hat`` per (state, draw), any shape.
    nu_cap : float
        The cap of the fitted proxies.

    Returns
    -------
    int
        Number of entries above the cap.
    """
    return int(np.sum(est_nu > nu_cap))
