"""Compute the allocation rules A0 to A5, the weights on the two forecasters.

The study design is docs/study/proposal_and_methods_v3.md (v3). *CP*, the
analog forecaster (context parroting), copies the future of the nearest past
delay vector. *PLP*, the physics-based forecaster (latent-state
propagation), estimates the hidden state, then integrates the known
equations. A blend is ``w * CP + (1 - w) * PLP``. An *allocation rule* gives
the weight ``w`` on CP for each state and each horizon (steps ahead). The
weights have the shape ``(n, E, nH)``, with ``n`` states, ``E`` evaluation
draws and ``nH`` horizons.

The rules are A0 (CP alone), A1 (PLP alone), A2 (one global weight), A3 (a
learned error predictor), A4 (the closed-form weight from the four local
predictability conditions) and A5 (a few regimes from a decision tree).
*Oracle* values use the true state. *Deployable* values use only the
observations. The oracle rules A4o and A* are references only.

Leakage rule (Methods v2, section M8): oracle values are training targets
only, on the construction and calibration splits. At evaluation, A0 to A5
use only deployable values.

The inputs come from ``ensemble`` (moments, evaluation draws) and
``oracle`` (the exact best weights). ``pipeline`` fits and scores the
rules, and ``h1`` to ``h3`` test the hypotheses. The moments are defined in
``ensemble`` and ``oracle``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares, nnls
from sklearn.tree import DecisionTreeRegressor

from .data import sklearn_seed
from .ensemble import EnsembleMoments, EvaluationDraws
from .networks import TrainedNetwork, train_mlp
from .oracle import (
    characteristic_horizon,
    curvature,
    excess_mse,
    hybrid_mse,
    oracle_weight,
    realized_horizon,
)
from .provenance import index_digest
from .statistics import kaplan_meier

# Display label of each allocation rule, by rule ID.
RULE_LABELS: dict[str, str] = {
    "A0": "CP alone",
    "A1": "PLP alone",
    "A2": "Global fixed weight",
    "A3": "Error-predictor allocator (Heuer-inspired)",
    "A4": "LPC closed form (deployable)",
    "A5": "LPC regimes (deployable)",
    "A4o": "LPC closed form (oracle seeds)",
    "A*": "Oracle state-optimal weight",
}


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


def closed_form_weight(eps_sq: np.ndarray, delta_sq: np.ndarray) -> np.ndarray:
    """Return the closed-form weight on CP (FW Corollary 1).

    The weight is ``w = delta^2 / (eps^2 + delta^2)``, with ``eps`` the
    analog seed and ``delta`` the estimation seed. A smaller ``eps`` gives CP
    more weight. The denominator is floored at ``1e-300``. The arguments
    have any common shape.
    """
    return delta_sq / np.maximum(eps_sq + delta_sq, 1e-300)


def closed_form_floor_count(eps_sq: np.ndarray, delta_sq: np.ndarray) -> int:
    """Count the entries where the ``1e-300`` floor of the weight binds.

    The floor in :func:`closed_form_weight` binds where
    ``eps^2 + delta^2 < 1e-300``. The theory gives ``eps^2 > 0`` (FW
    Lemma 1). Thus a nonzero count on oracle seeds (A4o) or on proxies (A4)
    is a warning sign. A NaN does not count, because ``NaN < x`` is False.
    The NaN goes into the weight.

    Parameters
    ----------
    eps_sq, delta_sq : np.ndarray
        Squared seeds, any common shape.

    Returns
    -------
    int
        Number of entries with ``eps_sq + delta_sq < 1e-300``.
    """
    return int(np.sum(eps_sq + delta_sq < 1e-300))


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


def constant_target_count(
    w_target: np.ndarray, log_t_target: np.ndarray
) -> int:
    """Count the tree targets whose spread is below the ``1e-12`` guard.

    :func:`fit_regime_tree` divides each target by ``std + 1e-12``. For a
    constant target (standard deviation 0, or round-off of order 1e-16),
    the guard is then larger than the spread. This function counts such
    target columns. The targets do not depend on the number of regimes
    ``K``, so the caller counts once for each fit.

    Parameters
    ----------
    w_target, log_t_target : np.ndarray
        The two per-state targets, each of shape ``(n,)``.

    Returns
    -------
    int
        0, 1 or 2.
    """
    targets = np.column_stack([w_target, log_t_target])
    return int(np.sum(targets.std(axis=0) < 1e-12))


def _pooled_sums(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sum b, sum c)`` per horizon over a pool of states.

    The per-state moments are ``b = E[e_P (e_P - e_C)]`` and the curvature
    ``c = E[(e_C - e_P)^2]`` (squared error units). ``e_C`` and ``e_P`` are
    the CP and PLP forecast errors against the noise-free truth. ``E`` is
    the mean over the noise draws of a state. With ``members=None``, the
    pool is every state. Otherwise it is the listed state indices.
    """
    rows = slice(None) if members is None else np.asarray(members)
    numerator = np.sum((moments.sq_plp - moments.cross)[rows], axis=0)
    denominator = np.sum(curvature(moments)[rows], axis=0)
    return numerator, denominator


def pooled_floor_count(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> int:
    """Count horizons where a pooled curvature is below the ``1e-300`` floor.

    The count applies to A2 (:func:`global_weight`, all states) and to the
    regime weights (:func:`regime_weight`, the given members). The
    denominator is ``sum_i c_i`` per horizon, as in those functions. The
    pooled weight divides by that sum. A sum below the floor leaves the
    weight undefined at that horizon. No per-state lower bound on ``c_i`` is
    claimed. A bound such as ``c_i >= rho^2 / k`` needs the expectation to
    include the library noise, and that hypothesis is not established. The
    smallest per-state curvature in the DEV-2 prototype data is
    ``0.012 rho^2``. A nonzero count is a warning sign.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments, arrays of shape ``(n, nH)``.
    members : np.ndarray, optional
        State indices of the pool (default: all states).

    Returns
    -------
    int
        Number of horizons with ``sum c < 1e-300``.
    """
    _, denominator = _pooled_sums(moments, members)
    return int(np.sum(denominator < 1e-300))


@dataclass
class ErrorPredictor:
    """Hold A3, the Heuer-inspired allocator of learned forecast errors.

    Heuer et al. (2026) give the machine-learning (ML) part a second output
    that predicts its own loss. They blend the ML and physics forecasts with
    a ramp on that predicted error. The adaptation here predicts the log
    squared error ``log e^2`` of CP and of PLP from the raw delay vector. It
    combines them by inverse error, ``w = e_P^2 / (e_C^2 + e_P^2)``. This is
    Bates-Granger weighting with learned errors that change with the state.
    The network fits the mean of ``log e^2``. Thus each ``e^2`` in ``w`` is a
    geometric mean of the squared error, not the expected squared error.

    ``weights`` clips the log ratio of the two predicted errors to ``+-50``
    before ``exp``. This overflow guard changes the weight by less than
    ``2e-22``, so it is not counted.

    Attributes
    ----------
    network : TrainedNetwork
        Network that predicts ``log e^2`` of CP, then of PLP, at ``grid``.
    grid : np.ndarray
        Horizons of the network outputs (steps).
    """

    network: TrainedNetwork
    grid: np.ndarray

    @classmethod
    def fit(
        cls,
        inputs: np.ndarray,
        cp_err: np.ndarray,
        plp_err: np.ndarray,
        grid: np.ndarray,
        noise: float,
        width: int,
        epochs: int,
        rng: np.random.Generator,
    ) -> "ErrorPredictor":
        """Train on the construction states and their kept oracle draws.

        Parameters
        ----------
        inputs : np.ndarray
            Noisy delay vectors, shape ``(n, K, D)``, with ``K`` draws and
            delay dimension ``D``.
        cp_err, plp_err : np.ndarray
            Realized errors at ``grid``, shape ``(n, K, nG)``, with ``nG``
            grid horizons.
        grid : np.ndarray
            Horizons of the network outputs (steps).
        noise : float
            Noise level ``rho`` (fraction of sigma_x). It sets the floor
            ``(0.1 rho)^2`` under the logarithm.
        width : int
            Hidden width of the network.
        epochs : int
            Number of training epochs.
        rng : np.random.Generator
            Randomness for the network (see ``networks.train_mlp``). The
            caller builds it from ``make_rng(seed, system, embed_dim,
            "allocator")``. The owner is to review this before the freeze.

        Returns
        -------
        ErrorPredictor
            The trained allocator.
        """
        floor = (0.1 * noise) ** 2
        targets = np.concatenate(
            [np.log(cp_err**2 + floor), np.log(plp_err**2 + floor)], axis=-1
        )
        net = train_mlp(
            inputs.reshape(-1, inputs.shape[-1]),
            targets.reshape(-1, targets.shape[-1]),
            width,
            epochs,
            rng,
        )
        return cls(network=net, grid=np.asarray(grid))

    def weights(self, inputs: np.ndarray, horizons: np.ndarray) -> np.ndarray:
        """Return the weights on CP at ``horizons`` for inputs ``(n, E, D)``.

        The result has the shape ``(n, E, len(horizons))``.
        """
        pred = np.asarray(
            self.network.predict(inputs.reshape(-1, inputs.shape[-1]))
        )
        n_grid = len(self.grid)
        log_cp, log_plp = pred[:, :n_grid], pred[:, n_grid:]

        def interp(logs: np.ndarray) -> np.ndarray:
            """Interpolate each row from ``grid`` to ``horizons``."""
            return np.stack(
                [np.interp(horizons, self.grid, row) for row in logs]
            )

        diff = interp(log_cp) - interp(log_plp)  # log(e_C^2 / e_P^2)
        weight = 1.0 / (1.0 + np.exp(np.clip(diff, -50, 50)))
        return weight.reshape(*inputs.shape[:2], len(horizons))


def _pooled_weight(
    moments: EnsembleMoments, members: np.ndarray | None = None
) -> np.ndarray:
    """Return the clipped pooled minimizer ``clip(sum b / sum c, 0, 1)``.

    The denominator is floored at ``1e-300``. ``b`` and ``c`` are as in
    ``_pooled_sums``.
    """
    numerator, denominator = _pooled_sums(moments, members)
    return np.clip(numerator / np.maximum(denominator, 1e-300), 0.0, 1.0)


def global_weight(moments: EnsembleMoments) -> np.ndarray:
    """Return A2, the one weight that minimizes the pooled error, per horizon.

    The result has the shape ``(nH,)``: one weight for all states at each
    horizon (dimensionless).
    """
    return _pooled_weight(moments)


def state_horizon_target(
    moments: EnsembleMoments, noise: float, theta: float
) -> np.ndarray:
    """Return the characteristic horizon of the oracle blend per state.

    The *characteristic horizon* is the first horizon (steps) at which the
    error of the best blend exceeds the tolerance ``theta``. If the error
    never exceeds it, the horizon is *censored* at the largest horizon
    ``H_max``. ``noise`` is ``rho`` (fraction of sigma_x).
    """
    mse = hybrid_mse(moments, oracle_weight(moments))
    horizon, _ = characteristic_horizon(mse, moments.horizons, noise, theta)
    return horizon


@dataclass
class RegimeMap:
    """Hold A5, a regression tree that puts profiles into regimes.

    The map is ``F_hat -> k -> (w_k(H), T_k)``. Each profile goes to one
    regime ``k``. Each regime has one weight per horizon and one median
    horizon.

    Attributes
    ----------
    tree : DecisionTreeRegressor
        Tree fitted on the construction split.
    leaf_ids : np.ndarray
        Leaf node IDs. Regime ``k`` is leaf ``leaf_ids[k]``.
    weights : np.ndarray
        Best regime weights from the calibration split, shape ``(K, nH)``
        (Theorem P3(a), proposal_and_methods_v3.md).
    horizons_km : np.ndarray
        Kaplan-Meier median horizon per regime (steps). NaN if the median is
        not reached.
    empty : np.ndarray or None
        Boolean, shape ``(K,)``. True where regime ``k`` had no calibration
        (state, draw). Its weights are then the ``fallback`` row (A2) and its
        Kaplan-Meier horizon is NaN (``empty_regime_fallback``). None for
        hand-built maps.
    pooled_curvature_floor : int
        Number of (regime, horizon) pools whose summed curvature was below
        the ``1e-300`` floor of :func:`regime_weight`. A nonzero value is a
        warning sign. 0 for hand-built maps.
    """

    tree: DecisionTreeRegressor
    leaf_ids: np.ndarray
    weights: np.ndarray
    horizons_km: np.ndarray
    empty: np.ndarray | None = None
    pooled_curvature_floor: int = 0

    @property
    def n_regimes(self) -> int:
        """Number of regimes ``K``."""
        return len(self.leaf_ids)

    def assign(self, profile: np.ndarray) -> np.ndarray:
        """Return the regime index for profiles of shape ``(..., p)``.

        ``p`` is the number of profile columns that the tree was fitted on.
        """
        leaves = self.tree.apply(profile.reshape(-1, profile.shape[-1]))
        return np.searchsorted(self.leaf_ids, leaves).reshape(
            profile.shape[:-1]
        )

    def leaf_digest(self, *profiles: np.ndarray) -> str:
        """Return a SHA-256 fingerprint of the leaf of every (state, draw).

        The leaf IDs are ``tree.apply`` of each array, with ``(n, E, p)``
        flattened to ``(n E, p)`` in C order. They are joined in the given
        order and hashed as int64 by :func:`lpcstudy.provenance.index_digest`.
        A change of the leaf of one state, or of the array order, changes the
        digest. The function only reads the fitted tree. It uses no random
        number and changes neither the tree nor the profiles. It records the
        A5 leaf membership of the calibration and test states, so two runs
        can be compared.

        Parameters
        ----------
        *profiles : np.ndarray
            Profile arrays of shape ``(n, E, p)``, for example the calibration
            and then the test profiles.

        Returns
        -------
        str
            64 lowercase hexadecimal characters.
        """
        leaves = [self.tree.apply(p.reshape(-1, p.shape[-1])) for p in profiles]
        return index_digest(np.concatenate(leaves))


def fit_regime_tree(
    profile: np.ndarray,
    w_target: np.ndarray,
    log_t_target: np.ndarray,
    n_regimes: int,
    seed: int,
) -> DecisionTreeRegressor:
    """Fit a two-output CART tree on the deployable profile.

    A classification and regression tree (CART) splits the profile space
    greedily. The fit uses only the construction split.

    Parameters
    ----------
    profile : np.ndarray
        Profiles, shape ``(n, E, p)``.
    w_target : np.ndarray
        Best weight of each state at the reference horizon ``H_ref``, shape
        ``(n,)`` (dimensionless).
    log_t_target : np.ndarray
        Log characteristic horizon per state, shape ``(n,)``.
    n_regimes : int
        Number of leaves ``K``.
    seed : int
        Study seed. The seed of the tree comes from it.

    Returns
    -------
    DecisionTreeRegressor
        The fitted tree. Both targets are standardized, so they have equal
        importance.
    """
    n_states, n_draws, _ = profile.shape
    targets = np.column_stack([w_target, log_t_target])
    targets = (targets - targets.mean(axis=0)) / (targets.std(axis=0) + 1e-12)
    tree = DecisionTreeRegressor(
        max_leaf_nodes=n_regimes,
        min_samples_leaf=max(10, n_states * n_draws // 50),
        random_state=sklearn_seed(seed, "regime-tree"),
    )
    tree.fit(
        profile.reshape(-1, profile.shape[-1]),
        np.repeat(targets, n_draws, axis=0),
    )
    return tree


def regime_weight(moments: EnsembleMoments, members: np.ndarray) -> np.ndarray:
    """Return the best common weight of a regime, per horizon.

    This is Theorem P3(a), proposal_and_methods_v3.md. The mean excess error
    over the members is ``sum_i c_i (w - u_i)^2 / n + const``. It is a
    strictly convex quadratic in ``w``, with ``b_i`` and ``c_i`` as in
    ``_pooled_sums`` and the unclipped optima ``u_i = b_i / c_i``. Its vertex
    is ``sum_i c_i u_i / sum_i c_i``. The minimizer on ``[0, 1]`` is the
    clipped vertex, ``w_S = clip(sum_i b_i / sum_i c_i, 0, 1)``: sum first,
    then clip. A ``c_i``-weighted mean of the clipped ``w*_i`` gives a
    different, wrong answer.

    The denominator keeps the ``1e-300`` floor of ``oracle_weight``. No
    per-state lower bound on ``c_i`` is claimed (see ``pooled_floor_count``).
    ``pooled_floor_count`` counts the pools where the floor binds. The output
    key is ``pooled_curvature_floor`` in the ``fitting`` block of
    ``handling``.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments of the states, arrays of shape ``(n, nH)``.
    members : np.ndarray
        State indices of the (state, draw) pairs of the regime, shape
        ``(m,)``. A state appears once per draw that falls in the regime.

    Returns
    -------
    np.ndarray
        Weights, shape ``(nH,)`` (dimensionless).

    Raises
    ------
    ValueError
        If ``members`` is empty.
    """
    members = np.asarray(members)
    if members.size == 0:
        raise ValueError("regime_weight needs at least one member")
    return _pooled_weight(moments, members)


def calibrate_regimes(
    tree: DecisionTreeRegressor,
    profile: np.ndarray,
    moments: EnsembleMoments,
    ev: EvaluationDraws,
    theta: float,
    fallback: np.ndarray,
) -> RegimeMap:
    """Compute the weight and median horizon of each regime on calibration.

    The weight of each regime is its best weight (Theorem P3(a)). The median
    horizon comes from a Kaplan-Meier estimate. That estimate handles
    *censored* runs: runs that are still accurate at the cutoff.

    Parameters
    ----------
    tree : DecisionTreeRegressor
        Fitted tree.
    profile : np.ndarray
        Calibration profiles, shape ``(n, E, p)``, with ``p`` the number of
        profile columns of the tree.
    moments : EnsembleMoments
        Calibration oracle moments. Their horizons are ``ev.horizons``.
    ev : EvaluationDraws
        Calibration evaluation draws, for the realized horizons.
    theta : float
        Error tolerance of the regime horizons.
    fallback : np.ndarray
        Weights, shape ``(nH,)``, for a regime with no calibration states.

    Returns
    -------
    RegimeMap
        The calibrated regime map. ``empty`` marks the regimes that use
        ``fallback``, with a NaN Kaplan-Meier horizon.
        ``pooled_curvature_floor`` counts the floored pools. Neither changes
        a weight.

    Notes
    -----
    The Kaplan-Meier horizon is computed only if the horizons are
    ``1, 2, ...`` with no gap. This function sees only the core cells, whose
    horizons are ``1..H_max`` (``fit_rules``). Thus the branch always runs
    here, and no regime is skipped without a report.
    """
    leaf_ids = np.nonzero(tree.tree_.children_left == -1)[0]
    leaves = tree.apply(profile.reshape(-1, profile.shape[-1])).reshape(
        profile.shape[:2]
    )
    regime = np.searchsorted(leaf_ids, leaves)
    n_regimes = len(leaf_ids)
    weights = np.tile(fallback, (n_regimes, 1)).astype(float)
    horizons_km = np.full(n_regimes, np.nan)
    empty = np.zeros(n_regimes, dtype=bool)
    pooled_floor = 0
    for k in range(n_regimes):
        state_idx, draw_idx = np.nonzero(regime == k)
        if state_idx.size == 0:
            empty[k] = True
            continue
        pooled_floor += pooled_floor_count(moments, state_idx)
        weights[k] = regime_weight(moments, state_idx)
        if np.array_equal(ev.horizons, np.arange(1, len(ev.horizons) + 1)):
            err = (
                weights[k] * ev.cp_err[state_idx, draw_idx]
                + (1 - weights[k]) * ev.plp_err[state_idx, draw_idx]
                - ev.verify_noise[state_idx, draw_idx]
            )
            dur, event = realized_horizon(err, ev.horizons, theta)
            horizons_km[k] = kaplan_meier(dur, event, len(ev.horizons)).median()
    return RegimeMap(
        tree=tree,
        leaf_ids=leaf_ids,
        weights=weights,
        horizons_km=horizons_km,
        empty=empty,
        pooled_curvature_floor=pooled_floor,
    )


def regime_regret(
    regime_map: RegimeMap,
    profile: np.ndarray,
    moments: EnsembleMoments,
    column: int,
) -> tuple[float, float]:
    """Return the mean abstraction regret and its ratio to the best single one.

    The *abstraction regret* is the extra error from the common weight of a
    regime instead of the best weight of the state.

    Parameters
    ----------
    regime_map : RegimeMap
        Regime map.
    profile : np.ndarray
        Profiles, shape ``(n, E, p)``.
    moments : EnsembleMoments
        Oracle moments of the same states.
    column : int
        Index of the horizon column.

    Returns
    -------
    tuple[float, float]
        The mean exact excess error ``V(w_k) - V(w*)`` (squared error
        units), Theorem P1(a). It equals ``c (w_k - w*)^2`` only for states
        whose ``w*`` is not clipped. The second value is its ratio to the
        mean of ``min(E e_C^2, E e_P^2)`` (dimensionless). The minimum is
        the definition of the best single forecaster of a state, not a
        guard.
    """
    regime = regime_map.assign(profile)
    w_k = regime_map.weights[regime, column]  # (n, E)
    # Only the three second moments enter ``excess_mse``. Slice them to one
    # column.
    one_column = replace(
        moments,
        horizons=moments.horizons[column : column + 1],
        sq_cp=moments.sq_cp[:, column : column + 1],
        sq_plp=moments.sq_plp[:, column : column + 1],
        cross=moments.cross[:, column : column + 1],
    )
    regret = float(np.mean(excess_mse(one_column, w_k[:, :, None])))
    best = float(
        np.mean(np.minimum(moments.sq_cp[:, column], moments.sq_plp[:, column]))
    )
    return regret, regret / best
